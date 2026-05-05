use embassy_stm32::Config;

/// Configure STM32H743 clocks for maximum performance.
/// Nucleo-H743ZI2: HSE = 8 MHz (from ST-Link MCO), SYSCLK target = 480 MHz.
pub fn system_config() -> Config {
    let mut config = Config::default();

    // RCC configuration for STM32H743.
    // The embassy-stm32 HAL handles PLL setup from these high-level settings.
    {
        use embassy_stm32::rcc::*;
        config.rcc.hse = Some(Hse {
            freq: embassy_stm32::time::Hertz(8_000_000),
            mode: HseMode::Bypass, // HSE from ST-Link MCO
        });
        config.rcc.pll1 = Some(Pll {
            source: PllSource::HSE,
            prediv: PllPreDiv::DIV1,
            mul: PllMul::MUL120,
            divp: Some(PllDiv::DIV2),  // SYSCLK = 480 MHz
            divq: Some(PllDiv::DIV8),  // SPI clock source
            divr: None,
        });
        config.rcc.sys = Sysclk::PLL1_P;
        config.rcc.ahb_pre = AHBPrescaler::DIV2;  // HCLK = 240 MHz
        config.rcc.apb1_pre = APBPrescaler::DIV2;  // APB1 = 120 MHz
        config.rcc.apb2_pre = APBPrescaler::DIV2;  // APB2 = 120 MHz
        config.rcc.apb3_pre = APBPrescaler::DIV2;
        config.rcc.apb4_pre = APBPrescaler::DIV2;
    }

    config
}
