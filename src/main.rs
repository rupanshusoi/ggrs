//! Command-line entry point: run scripts or a read-eval-print loop.

use ggs::interp::Interp;
use ggs::symbol::Symbol;
use ggs::value::Val;

const USAGE: &str = "\
Usage: ggs [OPTION | FILE]...

Runs ggs programs: Lisp source that uses the rewrite DSL (defrw, defrw*,
define-analysis, stochastic-search, run-rewrites, ...).  Files and options are
processed in the order given; with neither a file nor --eval, or with --repl,
a read-eval-print loop starts.

  FILE, --load FILE   load a source file
  --eval FORMS, -e    read and evaluate the forms in the argument
  --script FILE       load FILE and exit
  --repl              start the read-eval-print loop when the options are done
  --quit              do not start the read-eval-print loop
  --end-toplevel-options
                      the remaining arguments are for the program: *posix-argv*
  --version           print the version and exit
  --help, -h          print this text and exit

The options --non-interactive, --noinform, --no-userinit, --no-sysinit and
--disable-debugger of SBCL are accepted and ignored, so that a command line
written for `sbcl --load ...` keeps working.

Environment:
  GGS_JIT=0     run rule sets in the interpreter instead of compiling them
  GGS_FORK=0    run the searches of :nproc in one process, in turns
  GGS_PROF=F    write a sampling profile of the run to the file F
";

/// The read-eval-print loop, with the prompt and the output of SBCL's.
const REPL: &str = r#"
(let ((eof (gensym "EOF")))
  (loop
    (fresh-line)
    (write-string "* ")
    (finish-output)
    (%reset-output-column)
    (let ((form (read *standard-input* nil eof)))
      (when (eq form eof)
        (return))
      (handler-case
          (let ((results (multiple-value-list (eval form))))
            (setq *** ** ** * * (car results))
            (dolist (result results)
              (fresh-line)
              (prin1 result)))
        (error (e)
          (finish-output)
          (format *error-output* "~&~a: ~a~%" (type-of e) e)
          (finish-output *error-output*))))))
"#;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let child = std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(move || run(args))
        .expect("cannot start the interpreter thread");
    let code = child.join().unwrap_or(70);
    std::process::exit(code);
}

fn run(args: Vec<String>) -> i32 {
    ggs::prof::start();
    let code = run_args(args);
    ggs::prof::finish();
    code
}

enum Action {
    Load(String),
    Eval(String),
}

fn run_args(argv: Vec<String>) -> i32 {
    let mut actions = Vec::new();
    let mut repl = None;
    let mut i = 1;
    while i < argv.len() {
        let arg = argv[i].as_str();
        i += 1;
        match arg {
            "--help" | "-h" => {
                print!("{USAGE}");
                return 0;
            }
            "--version" => {
                println!("ggs {}", env!("CARGO_PKG_VERSION"));
                return 0;
            }
            "--eval" | "-e" | "--load" | "--script" => {
                let Some(value) = argv.get(i) else {
                    eprintln!("ggs: {arg} needs an argument");
                    return 2;
                };
                i += 1;
                actions.push(if arg == "--eval" || arg == "-e" { Action::Eval(value.clone()) } else { Action::Load(value.clone()) });
                if arg == "--script" {
                    repl = Some(false);
                }
            }
            "--repl" => repl = Some(true),
            "--quit" => repl = Some(false),
            "--non-interactive" | "--noinform" | "--no-userinit" | "--no-sysinit" | "--disable-debugger" => {
                if arg == "--non-interactive" {
                    repl = repl.or(Some(false));
                }
            }
            "--end-toplevel-options" => break,
            _ if arg.starts_with("--") => {
                eprintln!("ggs: unknown option {arg}\n\n{USAGE}");
                return 2;
            }
            path => actions.push(Action::Load(path.to_string())),
        }
    }
    let repl = repl.unwrap_or(actions.is_empty());

    // Nothing else runs in this process: the searches of :nproc may fork.
    ggs::stochastic::parallel::allow_fork(true);
    let mut it = Interp::new();
    it.set_stack_budget(900 << 20);
    let posix_argv = Val::list_from(argv.iter().map(|a| Val::string(a.as_str())));
    it.cell(Symbol::intern("*POSIX-ARGV*")).value = posix_argv;
    for action in actions {
        let result = match &action {
            Action::Load(path) => it.load_file(path),
            Action::Eval(forms) => it.eval_str(forms),
        };
        if let Err(u) = result {
            ggs::builtins::io::flush_all(&mut it);
            eprintln!("{}", it.describe_unwind(u));
            return 1;
        }
    }
    if repl {
        for name in ["*", "**", "***"] {
            let variable = Symbol::intern(name);
            let cell = it.cell(variable);
            cell.special = true;
            if cell.value.is_unbound() {
                cell.value = Val::NIL;
            }
        }
        // An exit that is not an error (a `throw` to nowhere, say) leaves the
        // loop; report it and go on.
        while let Err(u) = it.eval_str(REPL) {
            ggs::builtins::io::flush_all(&mut it);
            eprintln!("{}", it.describe_unwind(u));
        }
    }
    ggs::builtins::io::flush_all(&mut it);
    0
}
