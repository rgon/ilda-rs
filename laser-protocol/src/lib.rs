#![no_std]

pub mod buffer;
pub mod command;
pub mod frame;
pub mod point;
pub mod wire;

pub use command::Command;
pub use frame::LaserFrame;
pub use point::LaserPoint;
pub use wire::{MsgType, PacketHeader};

/// Default UDP port for laser stream traffic.
pub const DEFAULT_PORT: u16 = 7765;

/// Default scan rate in points per second.
pub const DEFAULT_SCAN_RATE: u32 = 30_000;

/// mDNS-SD service type for laser devices.
pub const MDNS_SERVICE_TYPE: &str = "_laser._udp.local.";
