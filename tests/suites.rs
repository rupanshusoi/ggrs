//! The `ggs` program on the test suites of the original library (copied
//! unchanged into `tests/upstream`), and on the trajectories that the original
//! prints under SBCL.

use std::io::Read;
use std::process::{Command, Stdio};

fn ggs() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ggs"));
    command.current_dir(env!("CARGO_MANIFEST_DIR"));
    command
}

fn run(command: &mut Command) -> String {
    let output = command.stdin(Stdio::null()).output().expect("cannot run ggs");
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        output.status.success(),
        "ggs failed: {}\n{}\n{}",
        output.status,
        tail(&text),
        tail(&String::from_utf8_lossy(&output.stderr))
    );
    text
}

fn tail(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(40)..].join("\n")
}

/// What FiveAM says at the end of `run!`: the numbers of checks that ran,
/// passed and failed.
fn summary(text: &str) -> (u32, u32, u32) {
    let number = |label: &str| -> u32 {
        let line = text.lines().rev().find(|l| l.trim_start().starts_with(label)).unwrap_or_else(|| panic!("no {label:?} in\n{}", tail(text)));
        let digits: String = line.trim_start()[label.len()..].chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit()).collect();
        digits.parse().unwrap()
    };
    (number("Did"), number("Pass:"), number("Fail:"))
}

#[test]
fn upstream_stochastic_suite() {
    let text = run(ggs()
        .args(["tests/lisp/fiveam.lisp"])
        .args(["search", "analysis", "redefinition"].map(|f| format!("tests/upstream/stochastic/{f}.lisp")))
        .args(["--eval", "(run! :ggs/stochastic)"]));
    let (did, pass, fail) = summary(&text);
    assert_eq!((pass, fail), (did, 0), "{}", tail(&text));
    assert!(did > 5000, "only {did} checks ran");
}

#[test]
fn upstream_eqsat_suite() {
    let text = run(ggs()
        .args(["tests/lisp/fiveam.lisp", "tests/lisp/eqsat-support.lisp"])
        .args(["simple", "math", "matmul", "redefinition"].map(|f| format!("tests/upstream/eqsat/{f}.lisp")))
        .args(["--eval", "(run! :ggs/eqsat)"]));
    let (did, pass, fail) = summary(&text);
    assert_eq!((pass, fail), (did, 0), "{}", tail(&text));
    assert!(did >= 110, "only {did} checks ran");
}

/// Every search of `tests/golden/trajectories.lisp` prints exactly what the
/// original prints under SBCL, with the rule sets compiled and interpreted,
/// and with the searches of `:nproc` forked and taking turns.
#[test]
fn trajectories_are_those_of_sbcl() {
    let mut reference = String::new();
    let mut gunzip = Command::new("gzip")
        .args(["-dc", "tests/golden/trajectories.sbcl.txt.gz"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .stdout(Stdio::piped())
        .spawn()
        .expect("cannot run gzip");
    gunzip.stdout.take().unwrap().read_to_string(&mut reference).unwrap();
    assert!(gunzip.wait().unwrap().success());
    assert!(reference.lines().count() > 100);

    for (variable, value) in [("GGS_JIT", "1"), ("GGS_JIT", "0"), ("GGS_FORK", "0")] {
        let text = run(ggs()
            .env(variable, value)
            .stderr(Stdio::null())
            .args(["bench/workloads.lisp", "bench/workloads-user.lisp", "tests/golden/trajectories.lisp"]));
        if text != reference {
            let line = text.lines().zip(reference.lines()).position(|(a, b)| a != b).unwrap_or(0);
            panic!(
                "{variable}={value}: line {} differs\n  port: {:?}\n  SBCL: {:?}",
                line + 1,
                text.lines().nth(line),
                reference.lines().nth(line)
            );
        }
    }
}

#[test]
fn repl_prints_like_sbcl() {
    use std::io::Write;
    let mut child = ggs()
        .args(["--eval", "(in-package :ggs-user)", "--repl"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("cannot run ggs");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"(+ 1 2)\n(values 1 'a \"s\")\n(format t \"hi\")\n(values)\n(list * ** ***)\n(car 1)\n(defrw r (f ?x) ?x)\n")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    // What SBCL prints for the same input, up to the error (where SBCL enters
    // its debugger).
    assert_eq!(text, "* 3\n* 1\nA\n\"s\"\n* hi\nNIL\n* * (NIL NIL 1)\n* * (((F ?X) (WHEN T (YIELD-REWRITE ?X))))\n* ");
    assert!(String::from_utf8_lossy(&output.stderr).contains("TYPE-ERROR"));
}

#[test]
fn command_line() {
    let text = run(ggs().args(["--noinform", "--non-interactive", "--eval", "(print (+ 1 2))", "-e", "(princ *posix-argv*)", "--end-toplevel-options", "x", "--y"]));
    assert!(text.starts_with("\n3 (") && text.ends_with("--end-toplevel-options x --y)"), "{text:?}");
    let version = run(ggs().arg("--version"));
    assert_eq!(version.trim(), concat!("ggs ", env!("CARGO_PKG_VERSION")));
    assert!(run(ggs().arg("--help")).starts_with("Usage: ggs"));

    let unknown = ggs().arg("--no-such-option").output().unwrap();
    assert_eq!(unknown.status.code(), Some(2));
    let failing = ggs().args(["--eval", "(error \"boom\")"]).output().unwrap();
    assert_eq!(failing.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&failing.stderr).contains("boom"));
}
