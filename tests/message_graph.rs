use bp_engine::{DecodeError, GraphBuildScratch, MessageGraph};
use sgraph::{
    CheckId, Constant, ExplicitMatrix, NeighborBuf, NeighborGen, Uniform,
};

#[test]
fn generator_round_trip_and_independent_transpose() {
    let variables = 37u64;
    let checks = 53u64;
    let generator = Uniform::new(
        variables,
        Constant::new(5).unwrap(),
        0x4250_4752_4150_4801,
    )
    .unwrap();
    let graph = MessageGraph::from_generator(&generator, variables, checks).unwrap();

    let mut generated = NeighborBuf::with_capacity(5);
    let mut expected_edges = Vec::new();
    let mut expected_var_degree = vec![0usize; variables as usize];
    for check in 0..checks {
        generator
            .neighbors(CheckId::new(check), &mut generated)
            .unwrap();
        let mut row: Vec<u32> = generated
            .support()
            .iter()
            .map(|variable| u32::try_from(variable.get()).unwrap())
            .collect();
        row.sort_unstable();
        assert_eq!(graph.check_neighbors(check as u32).unwrap(), row);
        for variable in row {
            expected_edges.push((check as u32, variable));
            expected_var_degree[variable as usize] += 1;
        }
    }

    assert_eq!(graph.edge_count() as usize, expected_edges.len());
    assert_eq!(graph.max_check_degree(), 5);
    assert_eq!(
        graph.max_variable_degree() as usize,
        expected_var_degree.iter().copied().max().unwrap(),
    );

    let mut independent_transpose = vec![Vec::new(); variables as usize];
    for (edge, &(check, variable)) in expected_edges.iter().enumerate() {
        independent_transpose[variable as usize].push((check, edge as u32));
    }
    for variable in 0..variables as u32 {
        let actual: Vec<(u32, u32)> = graph
            .variable_edges(variable)
            .unwrap()
            .iter()
            .map(|&edge| (expected_edges[edge as usize].0, edge))
            .collect();
        assert_eq!(actual, independent_transpose[variable as usize]);
        assert_eq!(actual.len(), expected_var_degree[variable as usize]);
    }
}

#[test]
fn explicit_matrix_matches_rows_as_sets() {
    let matrix = ExplicitMatrix::new(
        vec![0, 3, 5, 8],
        vec![5, 0, 3, 4, 1, 2, 5, 0],
        6,
    )
    .unwrap();
    let graph = MessageGraph::from_explicit(&matrix).unwrap();

    assert_eq!(graph.variable_count(), 6);
    assert_eq!(graph.check_count(), 3);
    for row in 0..matrix.rows() {
        let mut expected: Vec<u32> = matrix
            .row(row)
            .unwrap()
            .iter()
            .map(|&column| column as u32)
            .collect();
        expected.sort_unstable();
        assert_eq!(graph.check_neighbors(row as u32).unwrap(), expected);
    }
}

#[test]
fn geometry_errors_leave_existing_graph_unchanged() {
    let matrix = ExplicitMatrix::new(vec![0, 2], vec![0, 1], 2).unwrap();
    let mut graph = MessageGraph::from_explicit(&matrix).unwrap();
    let before = graph.clone();
    let mut scratch = GraphBuildScratch::new(2);

    let error = graph
        .rebuild_from_generator(
            &matrix,
            u64::from(u32::MAX) + 1,
            1,
            &mut scratch,
        )
        .unwrap_err();
    assert!(matches!(error, DecodeError::GeometryOverflow { .. }));
    assert_eq!(graph, before);

    let error = graph
        .rebuild_from_generator(
            &matrix,
            2,
            u64::from(u32::MAX) + 1,
            &mut scratch,
        )
        .unwrap_err();
    assert!(matches!(error, DecodeError::GeometryOverflow { .. }));
    assert_eq!(graph, before);
}
