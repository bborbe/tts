//! HTTP routes. Everything interesting happens in [`crate::api`].

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::rejection::{BytesRejection, PathRejection};
use axum::extract::{Path, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{any, get, post};
use axum::Router;
use serde_json::{json, Value};

use crate::access;
use crate::api::{parse_body, Api, ApiError, ApiResult};
use crate::identity;
use crate::mcp;

type Shared = State<Arc<Api>>;
type RequestBody = Result<Bytes, BytesRejection>;
/// Fails if the path segment is not valid UTF-8 after decoding.
type RequestId = Result<Path<String>, PathRejection>;

pub fn router(api: Arc<Api>) -> Router {
    let guard = middleware::from_fn_with_state(Arc::clone(&api), refuse_foreign_pages);
    Router::new()
        .route("/", get(page))
        .route("/health", get(health))
        .route("/version", get(version))
        .route("/voices", get(voices))
        .route("/state", get(state))
        .route("/status/{message_id}", get(status))
        .route("/say", post(say))
        .route("/cancel", post(cancel))
        .route("/pause", post(pause))
        .route("/resume", post(resume))
        .route("/jump/{message_id}", post(jump))
        .route("/mcp", any(mcp_request))
        .fallback(not_found)
        .method_not_allowed_fallback(not_found)
        .layer(guard)
        .with_state(api)
}

async fn refuse_foreign_pages(State(api): Shared, request: Request, next: Next) -> Response {
    let headers = request.headers();
    let mut check = access::check_host(headers, &api.config.host);
    if request.method() == Method::POST || request.uri().path() == "/mcp" {
        check = check.and_then(|()| access::check_origin(headers));
    }
    match check {
        Ok(()) => next.run(request).await,
        Err(error) => error_answer(&error),
    }
}

async fn page() -> Response {
    answer(200, "text/html; charset=utf-8", identity::CURRENT.page())
}

async fn not_found() -> Response {
    answer(404, "text/plain; charset=utf-8", "Not Found")
}

async fn health() -> Response {
    json_answer(200, &json!({ "status": "ok" }))
}

async fn version() -> Response {
    json_answer(200, &json!(identity::CURRENT))
}

async fn voices(State(api): Shared) -> Response {
    json_answer(200, &api.voices())
}

async fn state(State(api): Shared) -> Response {
    finish(200, blocking(move || Ok(api.state())).await)
}

async fn status(State(api): Shared, id: RequestId) -> Response {
    finish(200, message_id(id).and_then(|id| api.status(&id)))
}

async fn say(State(api): Shared, body: RequestBody) -> Response {
    finish(202, read(body, false).and_then(|body| api.say(&body)))
}

async fn cancel(State(api): Shared, body: RequestBody) -> Response {
    finish(200, read(body, true).and_then(|body| api.cancel(&body)))
}

async fn pause(State(api): Shared, body: RequestBody) -> Response {
    finish(200, read(body, true).and_then(|body| api.pause(&body)))
}

async fn resume(State(api): Shared, body: RequestBody) -> Response {
    finish(200, read(body, true).and_then(|body| api.resume(&body)))
}

async fn jump(State(api): Shared, id: RequestId) -> Response {
    let result = match message_id(id) {
        Ok(id) => blocking(move || api.jump(&id)).await,
        Err(error) => Err(error),
    };
    finish(200, result)
}

async fn mcp_request(
    State(api): Shared,
    method: Method,
    headers: HeaderMap,
    body: RequestBody,
) -> Response {
    if method != Method::POST {
        let mut response = error_answer(&ApiError::new(405, "Method Not Allowed"));
        response
            .headers_mut()
            .insert(header::ALLOW, HeaderValue::from_static("POST"));
        return response;
    }
    let body = match body {
        Ok(body) => body,
        Err(rejection) => return error_answer(&rejected(&rejection)),
    };
    match blocking(move || Ok(mcp::handle(&api, &headers, &body))).await {
        Ok(mcp::Reply::Nothing) => answer(202, "application/json", ""),
        Ok(mcp::Reply::Json { status, body }) => json_answer(status, &body),
        Err(error) => error_answer(&error),
    }
}

fn message_id(id: RequestId) -> Result<String, ApiError> {
    id.map(|Path(id)| id)
        .map_err(|_| ApiError::new(404, "Unknown message ID: (not readable)"))
}

fn read(body: RequestBody, may_be_missing: bool) -> ApiResult {
    parse_body(&body.map_err(|r| rejected(&r))?, may_be_missing)
}

fn rejected(rejection: &BytesRejection) -> ApiError {
    ApiError::new(rejection.status().as_u16(), rejection.body_text())
}

/// Runs work that may wait for files, programs or other servers.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|error| {
            log::error!("a request failed: {error}");
            Err(ApiError::new(500, "Internal Server Error"))
        })
}

fn finish(success: u16, result: ApiResult) -> Response {
    match result {
        Ok(body) => json_answer(success, &body),
        Err(error) => error_answer(&error),
    }
}

fn error_answer(error: &ApiError) -> Response {
    json_answer(error.status, &error.body)
}

fn json_answer(status: u16, body: &Value) -> Response {
    answer(status, "application/json", body.to_string())
}

fn answer(status: u16, content_type: &'static str, body: impl Into<Body>) -> Response {
    let mut response = Response::new(body.into());
    *response.status_mut() =
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    response
}
