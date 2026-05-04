use mdns_sd::{ServiceDaemon, ServiceEvent};
use std::net::SocketAddr;
use std::time::Duration;

/// Discovered laser device on the network.
#[derive(Debug, Clone)]
pub struct LaserDevice {
    pub name: String,
    pub addr: SocketAddr,
}

/// Browse for laser devices via mDNS-SD for `timeout` duration.
pub fn discover_devices(timeout: Duration) -> Vec<LaserDevice> {
    let mdns = match ServiceDaemon::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("mDNS init failed: {e}");
            return Vec::new();
        }
    };

    let service_type = "_laser._udp.local.";
    let receiver = match mdns.browse(service_type) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("mDNS browse failed: {e}");
            return Vec::new();
        }
    };

    let mut devices = Vec::new();
    let deadline = std::time::Instant::now() + timeout;

    while std::time::Instant::now() < deadline {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        match receiver.recv_timeout(remaining) {
            Ok(ServiceEvent::ServiceResolved(info)) => {
                for addr in info.get_addresses() {
                    devices.push(LaserDevice {
                        name: info.get_fullname().to_string(),
                        addr: SocketAddr::new((*addr).into(), info.get_port()),
                    });
                }
            }
            Ok(_) => {} // SearchStarted, etc.
            Err(_) => break,
        }
    }

    let _ = mdns.shutdown();
    devices
}
