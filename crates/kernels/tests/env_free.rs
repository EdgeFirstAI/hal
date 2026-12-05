// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The `*_with_features` constructors read no environment.
//!
//! The test sets `EDGEFIRST_KERNELS_FORCE_TIER` to an unknown tier, which makes every
//! env-reading constructor fail.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
use edgefirst_kernels::{
    CpuFeatures, DType, KernelError, LutI8Plan, Quant, SigmoidParams, SigmoidPlan, Tier,
};

fn i8_params() -> SigmoidParams {
    SigmoidParams {
        input_dtype: DType::I8,
        input: Quant::new(0.1, 0),
        output_dtype: DType::I8,
        output: Quant::new(1.0 / 256.0, -128),
    }
}

#[test]
fn with_features_constructors_ignore_the_environment() {
    std::env::set_var("EDGEFIRST_KERNELS_FORCE_TIER", "wibble");
    let f = CpuFeatures::default();
    // The env-reading constructors see the unknown tier.
    assert!(matches!(
        SigmoidPlan::new(i8_params()),
        Err(KernelError::ForcedTierUnavailable { .. })
    ));
    assert!(matches!(
        LutI8Plan::from_table(DType::I8, [0; 256]),
        Err(KernelError::ForcedTierUnavailable { .. })
    ));
    assert!(matches!(
        LutI8Plan::sigmoid(DType::U8, Quant::new(0.1, 0), Quant::new(1.0 / 256.0, 0)),
        Err(KernelError::ForcedTierUnavailable { .. })
    ));
    // The env-free ones do not.
    let plan = SigmoidPlan::with_features(i8_params(), f).unwrap();
    assert_eq!(plan.tier(), Tier::Scalar);
    let lut = LutI8Plan::from_table_with_features(DType::I8, [0; 256], f).unwrap();
    assert_eq!(lut.tier(), Tier::Scalar);
    let lut = LutI8Plan::sigmoid_with_features(
        DType::U8,
        Quant::new(0.1, 0),
        Quant::new(1.0 / 256.0, 0),
        f,
    )
    .unwrap();
    assert_eq!(lut.tier(), Tier::Scalar);
}
