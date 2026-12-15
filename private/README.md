# private/ — work that is not magmaan

magmaan's repository holds magmaan: the library, its bindings, tests,
fixtures, experiments, benchmarks and maintainer docs. Everything else that
grows up around it lives here, one project per folder. Like `papers/`, the projects are kept in
the author's separate private research repository (under `sem/private/`); on the
maintainer's machine each `private/<name>` is a symlink into that checkout.
This README is the only tracked file; `private/*` is gitignored.

Typical residents:

- research notes, derivations, and exploratory scripts;
- talks and slide decks;
- collaborator handoffs, proposals, and correspondence drafts;
- funding and compute-allocation applications;
- evaluations of other people's papers;
- anything else that is yours but not the magmaan product.

Rules:

- **Never referenced from magmaan.** No tracked file may source, include, or
  read `private/**` (enforced for code by `cpp/tests/tools/check_layering.sh`).
  A private project may use magmaan freely.
- **Never tracked by magmaan.** `cpp/tests/tools/check_tracked_files.sh` fails if
  anything under `private/` other than this README is staged.
- **Committed in the research repository**, never in magmaan.

When a project is split out of magmaan, extract it with its history
(`git filter-repo --subdirectory-filter <path>` on a scratch clone), fold it into
the research repository under `sem/private/<name>/` (its `tools/fold.sh` does this),
and symlink it here.
