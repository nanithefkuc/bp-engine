use bp_engine::Llr;

#[test]
fn fixed_point_saturates_and_preserves_sentinels() {
    assert_eq!(<i8 as Llr>::MAX, 63);
    assert_eq!(<i8 as Llr>::INFINITY, 127);
    assert_eq!(<i8 as Llr>::saturating_add(60, 10), 63);
    assert_eq!(<i8 as Llr>::saturating_add(-60, -10), -63);
    assert_eq!(<i8 as Llr>::saturating_add(127, -3), 127);
    assert_eq!(<i8 as Llr>::saturating_add(-127, 3), -127);
    assert_eq!(<i8 as Llr>::saturating_add(127, -127), 0);

    assert_eq!(<i16 as Llr>::MAX, 16_383);
    assert_eq!(<i16 as Llr>::INFINITY, 32_767);
    assert_eq!(<i16 as Llr>::saturating_add(16_380, 10), 16_383);
    assert_eq!(<i16 as Llr>::saturating_sub(-16_380, 10), -16_383);
}

#[test]
fn float_reference_clamps_finite_values() {
    assert_eq!(<f32 as Llr>::from_f32(f32::INFINITY), f32::INFINITY);
    assert_eq!(<f32 as Llr>::from_f32(f32::NEG_INFINITY), f32::NEG_INFINITY);
    assert_eq!(
        <f32 as Llr>::saturating_add(f32::INFINITY, f32::NEG_INFINITY),
        0.0
    );
    assert_eq!(<f32 as Llr>::from_f32(2.0e6), <f32 as Llr>::MAX);
}
