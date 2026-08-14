use bp_engine::{CheckNode, SingleParity};

fn naive_offset_min_sum(input: &[i8], beta: i8) -> Vec<i8> {
    (0..input.len())
        .map(|target| {
            let mut negative = false;
            let mut minimum = i8::MAX;
            for (index, &value) in input.iter().enumerate() {
                if index != target {
                    negative ^= value < 0;
                    minimum = minimum.min(value.saturating_abs());
                }
            }
            let magnitude = minimum.saturating_sub(beta).max(0).min(63);
            if negative { -magnitude } else { magnitude }
        })
        .collect()
}

#[test]
fn compressed_offset_min_sum_matches_quadratic_oracle() {
    let rule = SingleParity::offset_min_sum(1.0);
    let fixtures = [
        vec![12, -7, 3, 19, -4],
        vec![-8, -8, 14, 22],
        vec![63, -63, 1],
        vec![5, -2],
    ];
    for mut actual in fixtures {
        let expected = naive_offset_min_sum(&actual, 1);
        <SingleParity as CheckNode<i8>>::update(&rule, &mut actual);
        assert_eq!(actual, expected);
    }
}

#[test]
fn normalized_and_offset_corrections_reduce_plain_magnitudes() {
    let input = [2.0, -3.0, 5.0, 7.0];
    let mut plain = input;
    let mut normalized = input;
    let mut offset = input;
    <SingleParity as CheckNode<f32>>::update(&SingleParity::min_sum(), &mut plain);
    <SingleParity as CheckNode<f32>>::update(
        &SingleParity::normalized_min_sum(0.75),
        &mut normalized,
    );
    <SingleParity as CheckNode<f32>>::update(
        &SingleParity::offset_min_sum(0.5),
        &mut offset,
    );
    assert_eq!(normalized, plain.map(|value| value * 0.75));
    assert_eq!(offset, plain.map(|value| value.signum() * (value.abs() - 0.5).max(0.0)));
}
