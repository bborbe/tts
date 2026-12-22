//! Keeps web pages of others away from the server. A browser sends any page's requests here, and the
//! headers `Host` and `Origin` tell where the page came from.

use std::net::IpAddr;

use axum::http::{header, HeaderMap};

use crate::api::ApiError;

const LOOPBACK: [&str; 3] = ["127.0.0.1", "localhost", "::1"];

/// Refuses names that somebody else can point to this computer (DNS rebinding). `listen` is the
/// configured host.
///
/// If the server listens on all addresses, every IP address is fine, too: a page can only be
/// rebound under a name. This keeps the use from the local network possible.
pub fn check_host(headers: &HeaderMap, listen: &str) -> Result<(), ApiError> {
    let host = text(headers, header::HOST).and_then(host_of);
    let is_known = host.is_some_and(|host| {
        let is_wildcard = listen.parse().is_ok_and(|ip: IpAddr| ip.is_unspecified());
        is_loopback(host)
            || host.eq_ignore_ascii_case(listen)
            || (is_wildcard && host.parse::<IpAddr>().is_ok())
    });
    if is_known {
        Ok(())
    } else {
        Err(ApiError::new(421, "Invalid Host header"))
    }
}

/// Allows pages of this computer and the page of this server under the address it was opened with.
/// Only browsers send an origin. The host has to be checked before.
pub fn check_origin(headers: &HeaderMap) -> Result<(), ApiError> {
    if !headers.contains_key(header::ORIGIN) {
        return Ok(());
    }
    let origin = text(headers, header::ORIGIN).and_then(|o| o.split_once("://"));
    let is_known = origin.is_some_and(|(_, authority)| {
        host_of(authority).is_some_and(is_loopback)
            || text(headers, header::HOST).is_some_and(|h| h.eq_ignore_ascii_case(authority))
    });
    if is_known {
        Ok(())
    } else {
        Err(ApiError::new(403, "Invalid Origin header"))
    }
}

fn is_loopback(host: &str) -> bool {
    LOOPBACK.iter().any(|name| host.eq_ignore_ascii_case(name))
}

fn text(headers: &HeaderMap, name: header::HeaderName) -> Option<&str> {
    headers.get(name)?.to_str().ok()
}

/// The host of `host`, `host:port`, `[v6]` or `[v6]:port`.
fn host_of(authority: &str) -> Option<&str> {
    let (host, port) = match authority.strip_prefix('[') {
        Some(rest) => rest.split_once(']')?,
        None => authority.split_at(authority.find(':').unwrap_or(authority.len())),
    };
    let is_valid = port.is_empty() || port.strip_prefix(':')?.parse::<u16>().is_ok();
    is_valid.then_some(host)
}

#[cfg(test)]
mod tests {
    use super::check_host;
    use axum::http::{header, HeaderMap, HeaderValue};

    fn allows(listen: &str, host: &'static str) -> bool {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static(host));
        check_host(&headers, listen).is_ok()
    }

    #[test]
    fn the_listen_address_decides_which_hosts_are_known() {
        let refused = [
            "evil.example",
            "127.0.0.1.evil.example",
            "mac.local",
            "::1",
            "[::1",
            "",
        ];
        for listen in ["127.0.0.1", "0.0.0.0", "::", "192.168.1.5"] {
            for host in ["127.0.0.1", "LOCALHOST:12000", "[::1]", "[::1]:80"] {
                assert!(allows(listen, host), "{listen}: {host}");
            }
            for host in refused.into_iter().chain(["192.168.1.5:x"]) {
                assert!(!allows(listen, host), "{listen}: {host}");
            }
            let on_all = ["0.0.0.0", "::"].contains(&listen);
            assert_eq!(allows(listen, "192.168.1.5:12000"), listen != "127.0.0.1");
            assert_eq!(allows(listen, "[fd00::5]:12000"), on_all, "{listen}");
        }
        assert!(allows("Mac.local", "mac.local:12000"));
        assert!(allows("fd00::5", "[fd00::5]:12000"));
    }
}
