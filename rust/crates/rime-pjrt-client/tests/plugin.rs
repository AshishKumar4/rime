//! The host plugin, as a C client sees it.

fn api() -> &'static rime_pjrt::Api {
    // SAFETY: a plugin's table is there for as long as the plugin is.
    unsafe { &*rime_pjrt_host::GetPjrtApi() }
}

#[test]
fn structs_are_laid_out_as_in_c() {
    let ours: Vec<(String, usize)> =
        rime_pjrt::layout().into_iter().map(|(name, value)| (name.to_owned(), value)).collect();
    assert_eq!(ours, rime_pjrt_client::layout());
}

#[test]
fn a_c_client_goes_through_the_life_of_a_program() {
    for form in ["generic.mlir", "1.27.3.mixed.mlirbc", "1.9.0.plain.mlirbc"] {
        let path = format!("{}/../rime-pjrt/tests/fixtures/add_one.{form}", env!("CARGO_MANIFEST_DIR"));
        let program = std::fs::read(&path).expect("a fixture");
        assert_eq!(rime_pjrt_client::run(api(), &program), Ok(()), "{form}: the line of c/client.c");
    }
}

/// Clients share nothing, so many may live at once and on many threads.
#[test]
fn clients_on_many_threads_do_not_mind_each_other() {
    let path = format!("{}/../rime-pjrt/tests/fixtures/add_one.generic.mlir", env!("CARGO_MANIFEST_DIR"));
    let program = std::fs::read(&path).expect("a fixture");
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| (0..20).for_each(|_| assert_eq!(rime_pjrt_client::run(api(), &program), Ok(()))));
        }
    });
}
