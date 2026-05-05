#![no_std]
#![no_main]

mod hw_config;
mod net;

use defmt::*;
use embassy_executor::Spawner;
use embassy_stm32::gpio::{Level, Output, Speed};
use embassy_stm32::spi::{self, Spi};
use embassy_stm32::time::Hertz;
use embassy_stm32::timer::simple_pwm::{PwmPin, SimplePwm};
use embassy_stm32::{bind_interrupts, eth, peripherals, Config};
use embassy_time::{Duration, Ticker};
use static_cell::StaticCell;

use laser_protocol::buffer::PointRingBuffer;
use laser_protocol::point::LaserPoint;
use laser_protocol::DEFAULT_SCAN_RATE;

use {defmt_rtt as _, panic_probe as _};

// Point buffer shared between network rx and scanner tasks.
// 2048 entries = ~68 ms of buffering at 30 kpps.
const POINT_BUFFER_SIZE: usize = 2048;

// Use a static cell for the shared buffer (single-core, ISR + task context).
static POINT_BUFFER: StaticCell<PointRingBuffer<POINT_BUFFER_SIZE>> = StaticCell::new();

bind_interrupts!(struct Irqs {
    ETH => eth::InterruptHandler;
});

#[embassy_executor::main]
async fn main(spawner: Spawner) {
    info!("laser-firmware starting");

    let config = hw_config::system_config();
    let p = embassy_stm32::init(config);

    // -----------------------------------------------------------------------
    // SPI DAC (galvanometer X/Y output)
    // Using SPI1: SCK=PA5, MOSI=PA7, CS=PA4 (directly driven GPIO)
    // Dual-channel DAC like MCP4922 or DAC8562
    // -----------------------------------------------------------------------
    let spi_config = {
        let mut cfg = spi::Config::default();
        cfg.frequency = Hertz(20_000_000); // 20 MHz SPI clock
        cfg
    };
    let spi = Spi::new_txonly(p.SPI1, p.PA5, p.PA7, p.DMA1_CH0, spi_config);
    let cs = Output::new(p.PA4, Level::High, Speed::VeryHigh);

    // -----------------------------------------------------------------------
    // PWM laser driver (RGB channels on TIM1)
    // CH1=PE9 (Red), CH2=PE11 (Green), CH3=PE13 (Blue)
    // -----------------------------------------------------------------------
    let ch1 = PwmPin::new_ch1(p.PE9, embassy_stm32::gpio::OutputType::PushPull);
    let ch2 = PwmPin::new_ch2(p.PE11, embassy_stm32::gpio::OutputType::PushPull);
    let ch3 = PwmPin::new_ch3(p.PE13, embassy_stm32::gpio::OutputType::PushPull);
    let pwm = SimplePwm::new(
        p.TIM1,
        Some(ch1),
        Some(ch2),
        Some(ch3),
        None, // ch4 unused
        Hertz(20_000), // 20 kHz PWM frequency
        Default::default(),
    );

    // -----------------------------------------------------------------------
    // Initialize shared point buffer
    // -----------------------------------------------------------------------
    let buffer = POINT_BUFFER.init(PointRingBuffer::new());

    // -----------------------------------------------------------------------
    // Ethernet + network stack
    // Nucleo-H743ZI2 uses RMII with LAN8742A PHY
    // -----------------------------------------------------------------------
    // Note: Ethernet setup requires embassy-net stack initialization.
    // The actual pin mapping and PHY config depend on the exact board revision.
    // See net.rs for the network task implementation.

    info!("peripherals initialized, spawning tasks");

    // Spawn the network receiver task.
    // spawner.spawn(net::net_task(...)).unwrap();

    // -----------------------------------------------------------------------
    // Scanner loop — runs at scan rate, pops points from buffer
    // -----------------------------------------------------------------------
    spawner.spawn(scanner_task(spi, cs, pwm)).unwrap();

    info!("all tasks spawned");
}

/// Timer-driven scanner task. Runs at the configured scan rate and outputs
/// one point per tick to the DAC and laser PWM.
#[embassy_executor::task]
async fn scanner_task(
    mut spi: Spi<'static, embassy_stm32::mode::Async>,
    mut cs: Output<'static>,
    mut pwm: SimplePwm<'static, peripherals::TIM1>,
) {
    let tick_us = 1_000_000 / DEFAULT_SCAN_RATE as u64;
    let mut ticker = Ticker::every(Duration::from_micros(tick_us));
    let mut underruns: u32 = 0;

    info!("scanner running at {} pps ({} us/point)", DEFAULT_SCAN_RATE, tick_us);

    // Enable PWM channels.
    use embassy_stm32::timer::Channel;
    pwm.enable(Channel::Ch1);
    pwm.enable(Channel::Ch2);
    pwm.enable(Channel::Ch3);
    let max_duty = pwm.get_max_duty();

    loop {
        ticker.next().await;

        // Pop next point from shared buffer.
        // SAFETY: single-core MCU, async executor is cooperative.
        // The network task and scanner task never preempt each other
        // within a single executor. For true ISR-driven scanning,
        // a critical section or atomic SPSC queue would be needed.
        let point = unsafe {
            let buf = &mut *core::ptr::addr_of_mut!(*POINT_BUFFER.as_mut());
            match buf.pop() {
                Some(p) => p,
                None => {
                    underruns = underruns.wrapping_add(1);
                    if underruns % 10000 == 1 {
                        warn!("buffer underrun (total: {})", underruns);
                    }
                    LaserPoint::blank()
                }
            }
        };

        // Write X/Y to SPI DAC (MCP4922 protocol: 16-bit command word).
        // Channel A = X, Channel B = Y
        let dac_x = mcp4922_word(0, point.x);
        let dac_y = mcp4922_word(1, point.y);

        cs.set_low();
        let _ = spi.write(&dac_x.to_be_bytes()).await;
        cs.set_high();

        cs.set_low();
        let _ = spi.write(&dac_y.to_be_bytes()).await;
        cs.set_high();

        // Set laser PWM duty cycles (scaled by intensity).
        let scale = point.intensity as u32;
        let r_duty = (point.r as u32 * scale * max_duty) / (255 * 255);
        let g_duty = (point.g as u32 * scale * max_duty) / (255 * 255);
        let b_duty = (point.b as u32 * scale * max_duty) / (255 * 255);

        pwm.set_duty(Channel::Ch1, r_duty);
        pwm.set_duty(Channel::Ch2, g_duty);
        pwm.set_duty(Channel::Ch3, b_duty);
    }
}

/// Build a MCP4922 16-bit command word.
/// `channel`: 0 = A, 1 = B
/// `value`: i16 laser coordinate, mapped to 12-bit unsigned DAC range.
fn mcp4922_word(channel: u8, value: i16) -> u16 {
    // Map i16 (-32768..32767) to 12-bit unsigned (0..4095)
    let unsigned = ((value as i32 + 32768) * 4095 / 65535) as u16;
    let mut word: u16 = 0;
    word |= (channel as u16 & 1) << 15; // Channel select
    word |= 1 << 13; // Gain = 1x
    word |= 1 << 12; // Output enable
    word |= unsigned & 0x0FFF;
    word
}
