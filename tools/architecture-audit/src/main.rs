//! Deterministic source-architecture metrics for the `tb` crate.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

mod runtime_vocabulary;

const REPORT_PATH: &str = "docs/architecture-audit.md";
const BASELINE_PATH: &str = "tools/architecture-audit/baseline.txt";

const FORBIDDEN_REVERSE_EDGES: &[(&str, &str)] = &[
    ("calculation", "ceh"),
    ("context", "ceh"),
    ("context", "xtb"),
    ("electronic", "ceh"),
    ("electronic", "xtb"),
    ("error", "ceh"),
    ("error", "xtb"),
    ("properties", "ceh"),
    ("properties", "xtb"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Visibility {
    Public,
    Crate,
    Private,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RootModule {
    name: String,
    visibility: Visibility,
    doc_hidden: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Metrics {
    source_files: usize,
    root_modules: usize,
    directed_root_edges: usize,
    strongly_connected_components: usize,
    cyclic_components: usize,
    largest_scc: usize,
    forbidden_reverse_edges: usize,
    externally_public_roots: usize,
    documented_public_roots: usize,
    hidden_compatibility_roots: usize,
    crate_private_roots: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Audit {
    metrics: Metrics,
    modules: Vec<RootModule>,
    edges: BTreeMap<String, BTreeSet<String>>,
    components: Vec<Vec<String>>,
    fan_in: BTreeMap<String, usize>,
    fan_out: BTreeMap<String, usize>,
    forbidden: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Baseline {
    directed_root_edges_max: usize,
    largest_scc_max: usize,
    externally_public_roots_max: usize,
    documented_public_roots_max: usize,
    forbidden_reverse_edges_max: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Ident(String),
    PathSep,
    LBrace,
    RBrace,
    Comma,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("architecture-audit: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if let [flag, paths @ ..] = args.as_slice() {
        if flag == "--check-runtime-vocabulary" {
            return runtime_vocabulary::check_expanded_files(paths);
        }
    }
    let root = workspace_root()?;
    let audit = audit_workspace(&root)?;
    let report = render_report(&audit);

    match args.as_slice() {
        [] => {
            print!("{report}");
            Ok(())
        }
        [flag] if flag == "--write" => {
            write_if_changed(&root.join(REPORT_PATH), &report)?;
            println!("wrote {REPORT_PATH}");
            Ok(())
        }
        [flag] if flag == "--write-baseline" => {
            if !audit.forbidden.is_empty() {
                return Err(format!(
                    "refusing to baseline forbidden reverse edges: {}",
                    format_edges(&audit.forbidden)
                ));
            }
            write_if_changed(&root.join(REPORT_PATH), &report)?;
            let baseline = Baseline::from_metrics(&audit.metrics);
            write_if_changed(&root.join(BASELINE_PATH), &baseline.render())?;
            println!("wrote {REPORT_PATH} and {BASELINE_PATH}");
            Ok(())
        }
        [flag] if flag == "--check" => check(&root, &audit, &report),
        _ => Err("usage: architecture-audit [--check|--write|--write-baseline|--check-runtime-vocabulary EXPANDED_RS...]".into()),
    }
}

fn workspace_root() -> Result<PathBuf, String> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| "architecture-audit must live under workspace/tools".into())
}

fn audit_workspace(root: &Path) -> Result<Audit, String> {
    let source_root = root.join("crates/tb/src");
    let lib_path = source_root.join("lib.rs");
    let lib = fs::read_to_string(&lib_path)
        .map_err(|error| format!("read {}: {error}", lib_path.display()))?;
    let modules = parse_root_modules(&lib);
    let root_names: BTreeSet<String> = modules.iter().map(|module| module.name.clone()).collect();

    let mut files = Vec::new();
    collect_rust_files(&source_root, &mut files)?;
    files.sort();

    let mut edges: BTreeMap<String, BTreeSet<String>> = root_names
        .iter()
        .map(|name| (name.clone(), BTreeSet::new()))
        .collect();

    for path in &files {
        let Some(owner) = owner_root(&source_root, path) else {
            continue;
        };
        let Some(targets) = edges.get_mut(&owner) else {
            continue;
        };
        let source = fs::read_to_string(path)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        for target in crate_root_references(&tokenize(&source)) {
            if target != owner && root_names.contains(&target) {
                targets.insert(target);
            }
        }
    }

    let components = strongly_connected_components(&edges);
    let fan_out = edges
        .iter()
        .map(|(name, targets)| (name.clone(), targets.len()))
        .collect::<BTreeMap<_, _>>();
    let mut fan_in = root_names
        .iter()
        .map(|name| (name.clone(), 0usize))
        .collect::<BTreeMap<_, _>>();
    for targets in edges.values() {
        for target in targets {
            *fan_in.entry(target.clone()).or_default() += 1;
        }
    }

    let forbidden = FORBIDDEN_REVERSE_EDGES
        .iter()
        .filter(|(from, to)| {
            edges
                .get(*from)
                .is_some_and(|targets| targets.contains(*to))
        })
        .map(|(from, to)| ((*from).to_string(), (*to).to_string()))
        .collect::<Vec<_>>();

    let metrics = Metrics {
        source_files: files.len(),
        root_modules: modules.len(),
        directed_root_edges: edges.values().map(BTreeSet::len).sum(),
        strongly_connected_components: components.len(),
        cyclic_components: components
            .iter()
            .filter(|component| component.len() > 1)
            .count(),
        largest_scc: components.iter().map(Vec::len).max().unwrap_or(0),
        forbidden_reverse_edges: forbidden.len(),
        externally_public_roots: modules
            .iter()
            .filter(|module| module.visibility == Visibility::Public)
            .count(),
        documented_public_roots: modules
            .iter()
            .filter(|module| module.visibility == Visibility::Public && !module.doc_hidden)
            .count(),
        hidden_compatibility_roots: modules
            .iter()
            .filter(|module| module.visibility == Visibility::Public && module.doc_hidden)
            .count(),
        crate_private_roots: modules
            .iter()
            .filter(|module| module.visibility == Visibility::Crate)
            .count(),
    };

    Ok(Audit {
        metrics,
        modules,
        edges,
        components,
        fan_in,
        fan_out,
        forbidden,
    })
}

fn collect_rust_files(directory: &Path, output: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(directory)
        .map_err(|error| format!("read directory {}: {error}", directory.display()))?
    {
        let path = entry
            .map_err(|error| format!("read entry in {}: {error}", directory.display()))?
            .path();
        if path.is_dir() {
            collect_rust_files(&path, output)?;
        } else if path.extension().and_then(|extension| extension.to_str()) == Some("rs") {
            output.push(path);
        }
    }
    Ok(())
}

fn owner_root(source_root: &Path, path: &Path) -> Option<String> {
    let relative = path.strip_prefix(source_root).ok()?;
    let mut components = relative.components();
    let first = components.next()?.as_os_str().to_str()?;
    if components.next().is_none() {
        let stem = path.file_stem()?.to_str()?;
        (!matches!(stem, "lib" | "main")).then(|| stem.to_string())
    } else {
        Some(first.to_string())
    }
}

fn parse_root_modules(source: &str) -> Vec<RootModule> {
    let mut modules = Vec::new();
    let mut doc_hidden = false;

    for raw_line in source.lines() {
        let line = raw_line.trim();
        if line.starts_with("#[") {
            doc_hidden |= line.contains("doc(hidden)");
            continue;
        }
        if line.is_empty() || line.starts_with("//") {
            continue;
        }

        let declaration = if let Some(rest) = line.strip_prefix("pub(crate) mod ") {
            Some((Visibility::Crate, rest))
        } else if let Some(rest) = line.strip_prefix("pub mod ") {
            Some((Visibility::Public, rest))
        } else {
            line.strip_prefix("mod ")
                .map(|rest| (Visibility::Private, rest))
        };

        if let Some((visibility, rest)) = declaration {
            if let Some(name) = module_name(rest) {
                modules.push(RootModule {
                    name,
                    visibility,
                    doc_hidden,
                });
            }
        }
        doc_hidden = false;
    }

    modules.sort_by(|left, right| left.name.cmp(&right.name));
    modules
}

fn module_name(declaration: &str) -> Option<String> {
    let declaration = declaration.trim();
    let declaration = declaration.strip_prefix("r#").unwrap_or(declaration);
    let end = declaration
        .bytes()
        .position(|byte| !is_ident_continue(byte))
        .unwrap_or(declaration.len());
    (end > 0).then(|| declaration[..end].to_string())
}

fn tokenize(source: &str) -> Vec<Token> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0usize;

    while index < bytes.len() {
        if bytes.get(index..index + 2) == Some(b"//") {
            index += 2;
            while index < bytes.len() && bytes[index] != b'\n' {
                index += 1;
            }
            continue;
        }
        if bytes.get(index..index + 2) == Some(b"/*") {
            index = skip_block_comment(bytes, index + 2);
            continue;
        }
        if let Some((hashes, content_start)) = raw_string_prefix(bytes, index) {
            index = skip_raw_string(bytes, content_start, hashes);
            continue;
        }
        if bytes[index] == b'"' {
            index = skip_quoted_string(bytes, index + 1);
            continue;
        }
        if bytes.get(index..index + 2) == Some(b"b\"") {
            index = skip_quoted_string(bytes, index + 2);
            continue;
        }
        if bytes.get(index..index + 2) == Some(b"::") {
            tokens.push(Token::PathSep);
            index += 2;
            continue;
        }
        match bytes[index] {
            b'{' => {
                tokens.push(Token::LBrace);
                index += 1;
            }
            b'}' => {
                tokens.push(Token::RBrace);
                index += 1;
            }
            b',' => {
                tokens.push(Token::Comma);
                index += 1;
            }
            b'r' if bytes.get(index + 1) == Some(&b'#')
                && bytes
                    .get(index + 2)
                    .is_some_and(|byte| is_ident_start(*byte)) =>
            {
                let start = index + 2;
                index = start + 1;
                while index < bytes.len() && is_ident_continue(bytes[index]) {
                    index += 1;
                }
                tokens.push(Token::Ident(source[start..index].to_string()));
            }
            byte if is_ident_start(byte) => {
                let start = index;
                index += 1;
                while index < bytes.len() && is_ident_continue(bytes[index]) {
                    index += 1;
                }
                tokens.push(Token::Ident(source[start..index].to_string()));
            }
            _ => index += 1,
        }
    }

    tokens
}

fn skip_block_comment(bytes: &[u8], mut index: usize) -> usize {
    let mut depth = 1usize;
    while index < bytes.len() && depth > 0 {
        if bytes.get(index..index + 2) == Some(b"/*") {
            depth += 1;
            index += 2;
        } else if bytes.get(index..index + 2) == Some(b"*/") {
            depth -= 1;
            index += 2;
        } else {
            index += 1;
        }
    }
    index
}

fn raw_string_prefix(bytes: &[u8], index: usize) -> Option<(usize, usize)> {
    let mut cursor = if bytes.get(index) == Some(&b'r') {
        index + 1
    } else if bytes.get(index..index + 2) == Some(b"br") {
        index + 2
    } else {
        return None;
    };
    let mut hashes = 0usize;
    while bytes.get(cursor) == Some(&b'#') {
        hashes += 1;
        cursor += 1;
    }
    (bytes.get(cursor) == Some(&b'"')).then_some((hashes, cursor + 1))
}

fn skip_raw_string(bytes: &[u8], mut index: usize, hashes: usize) -> usize {
    while index < bytes.len() {
        if bytes[index] == b'"'
            && bytes
                .get(index + 1..index + 1 + hashes)
                .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
        {
            return index + 1 + hashes;
        }
        index += 1;
    }
    index
}

fn skip_quoted_string(bytes: &[u8], mut index: usize) -> usize {
    while index < bytes.len() {
        match bytes[index] {
            b'\\' => index = (index + 2).min(bytes.len()),
            b'"' => return index + 1,
            _ => index += 1,
        }
    }
    index
}

fn is_ident_start(byte: u8) -> bool {
    byte == b'_' || byte.is_ascii_alphabetic()
}

fn is_ident_continue(byte: u8) -> bool {
    is_ident_start(byte) || byte.is_ascii_digit()
}

fn crate_root_references(tokens: &[Token]) -> BTreeSet<String> {
    let mut references = BTreeSet::new();
    let mut index = 0usize;

    while index + 2 < tokens.len() {
        if matches!(&tokens[index], Token::Ident(name) if name == "crate")
            && tokens[index + 1] == Token::PathSep
        {
            match &tokens[index + 2] {
                Token::Ident(name) => {
                    references.insert(name.clone());
                    index += 3;
                    continue;
                }
                Token::LBrace => {
                    index = collect_group_roots(tokens, index + 3, &mut references);
                    continue;
                }
                _ => {}
            }
        }
        index += 1;
    }

    references
}

fn collect_group_roots(
    tokens: &[Token],
    mut index: usize,
    references: &mut BTreeSet<String>,
) -> usize {
    let mut depth = 1usize;
    let mut branch_start = true;

    while index < tokens.len() && depth > 0 {
        match &tokens[index] {
            Token::LBrace => depth += 1,
            Token::RBrace => depth -= 1,
            Token::Comma if depth == 1 => branch_start = true,
            Token::Ident(name) if depth == 1 && branch_start => {
                if !matches!(name.as_str(), "crate" | "self" | "super") {
                    references.insert(name.clone());
                }
                branch_start = false;
            }
            _ => {}
        }
        index += 1;
    }

    index
}

fn strongly_connected_components(edges: &BTreeMap<String, BTreeSet<String>>) -> Vec<Vec<String>> {
    struct Tarjan<'a> {
        edges: &'a BTreeMap<String, BTreeSet<String>>,
        next_index: usize,
        stack: Vec<String>,
        on_stack: BTreeSet<String>,
        indices: BTreeMap<String, usize>,
        lowlink: BTreeMap<String, usize>,
        components: Vec<Vec<String>>,
    }

    impl Tarjan<'_> {
        fn visit(&mut self, node: &str) {
            let node_index = self.next_index;
            self.next_index += 1;
            self.indices.insert(node.to_string(), node_index);
            self.lowlink.insert(node.to_string(), node_index);
            self.stack.push(node.to_string());
            self.on_stack.insert(node.to_string());

            for target in self.edges.get(node).into_iter().flatten() {
                if !self.indices.contains_key(target) {
                    self.visit(target);
                    let lowlink = self.lowlink[node].min(self.lowlink[target]);
                    self.lowlink.insert(node.to_string(), lowlink);
                } else if self.on_stack.contains(target) {
                    let lowlink = self.lowlink[node].min(self.indices[target]);
                    self.lowlink.insert(node.to_string(), lowlink);
                }
            }

            if self.lowlink[node] == self.indices[node] {
                let mut component = Vec::new();
                while let Some(member) = self.stack.pop() {
                    self.on_stack.remove(&member);
                    component.push(member.clone());
                    if member == node {
                        break;
                    }
                }
                component.sort();
                self.components.push(component);
            }
        }
    }

    let mut tarjan = Tarjan {
        edges,
        next_index: 0,
        stack: Vec::new(),
        on_stack: BTreeSet::new(),
        indices: BTreeMap::new(),
        lowlink: BTreeMap::new(),
        components: Vec::new(),
    };

    for node in edges.keys() {
        if !tarjan.indices.contains_key(node) {
            tarjan.visit(node);
        }
    }
    tarjan
        .components
        .sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
    tarjan.components
}

fn render_report(audit: &Audit) -> String {
    let mut output = String::new();
    writeln!(output, "# Architecture audit").unwrap();
    writeln!(output).unwrap();
    writeln!(
        output,
        "Generated by `cargo run -p architecture-audit -- --write`."
    )
    .unwrap();
    writeln!(
        output,
        "The graph records explicit top-level `crate::module` references in `crates/tb/src`."
    )
    .unwrap();
    writeln!(output).unwrap();
    writeln!(output, "## Metrics").unwrap();
    writeln!(output).unwrap();
    writeln!(output, "| Metric | Value |").unwrap();
    writeln!(output, "|---|---:|").unwrap();
    for (name, value) in [
        ("Rust source files", audit.metrics.source_files),
        ("Root modules", audit.metrics.root_modules),
        ("Directed root edges", audit.metrics.directed_root_edges),
        (
            "Strongly connected components",
            audit.metrics.strongly_connected_components,
        ),
        ("Cyclic components", audit.metrics.cyclic_components),
        ("Largest SCC", audit.metrics.largest_scc),
        (
            "Forbidden reverse edges",
            audit.metrics.forbidden_reverse_edges,
        ),
        (
            "Externally public roots",
            audit.metrics.externally_public_roots,
        ),
        (
            "Documented public roots",
            audit.metrics.documented_public_roots,
        ),
        (
            "Hidden compatibility roots",
            audit.metrics.hidden_compatibility_roots,
        ),
        ("Crate-private roots", audit.metrics.crate_private_roots),
    ] {
        writeln!(output, "| {name} | {value} |").unwrap();
    }

    writeln!(output).unwrap();
    writeln!(output, "## Strongly connected components").unwrap();
    writeln!(output).unwrap();
    writeln!(output, "| Size | Modules |").unwrap();
    writeln!(output, "|---:|---|").unwrap();
    for component in &audit.components {
        let modules = component
            .iter()
            .map(|module| format!("`{module}`"))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(output, "| {} | {modules} |", component.len()).unwrap();
    }

    writeln!(output).unwrap();
    writeln!(output, "## Fan-in, fan-out, and exposure").unwrap();
    writeln!(output).unwrap();
    writeln!(output, "| Module | Fan-in | Fan-out | Exposure |").unwrap();
    writeln!(output, "|---|---:|---:|---|").unwrap();
    for module in &audit.modules {
        let exposure = match (module.visibility, module.doc_hidden) {
            (Visibility::Public, false) => "documented public",
            (Visibility::Public, true) => "hidden compatibility",
            (Visibility::Crate, _) => "crate-private",
            (Visibility::Private, _) => "private",
        };
        writeln!(
            output,
            "| `{}` | {} | {} | {exposure} |",
            module.name, audit.fan_in[&module.name], audit.fan_out[&module.name]
        )
        .unwrap();
    }

    writeln!(output).unwrap();
    writeln!(output, "## Directed edges").unwrap();
    writeln!(output).unwrap();
    for (source, targets) in &audit.edges {
        if targets.is_empty() {
            writeln!(output, "- `{source}` -> none").unwrap();
        } else {
            let targets = targets
                .iter()
                .map(|target| format!("`{target}`"))
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(output, "- `{source}` -> {targets}").unwrap();
        }
    }

    writeln!(output).unwrap();
    writeln!(output, "## Forbidden reverse edges").unwrap();
    writeln!(output).unwrap();
    if audit.forbidden.is_empty() {
        writeln!(output, "None.").unwrap();
    } else {
        for (source, target) in &audit.forbidden {
            writeln!(output, "- `{source}` -> `{target}`").unwrap();
        }
    }

    output
}

impl Baseline {
    fn from_metrics(metrics: &Metrics) -> Self {
        Self {
            directed_root_edges_max: metrics.directed_root_edges,
            largest_scc_max: metrics.largest_scc,
            externally_public_roots_max: metrics.externally_public_roots,
            documented_public_roots_max: metrics.documented_public_roots,
            forbidden_reverse_edges_max: 0,
        }
    }

    fn parse(source: &str) -> Result<Self, String> {
        let values = source
            .lines()
            .filter(|line| !line.trim_start().starts_with('#'))
            .filter_map(|line| line.split_once('='))
            .map(|(key, value)| {
                value
                    .trim()
                    .parse::<usize>()
                    .map(|value| (key.trim().to_string(), value))
                    .map_err(|error| format!("invalid baseline line {key}={value}: {error}"))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let get = |key: &str| {
            values
                .get(key)
                .copied()
                .ok_or_else(|| format!("missing baseline key {key}"))
        };
        Ok(Self {
            directed_root_edges_max: get("directed_root_edges_max")?,
            largest_scc_max: get("largest_scc_max")?,
            externally_public_roots_max: get("externally_public_roots_max")?,
            documented_public_roots_max: get("documented_public_roots_max")?,
            forbidden_reverse_edges_max: get("forbidden_reverse_edges_max")?,
        })
    }

    fn render(&self) -> String {
        format!(
            concat!(
                "# Upper bounds; lower values are architectural improvements.\n",
                "directed_root_edges_max={}\n",
                "largest_scc_max={}\n",
                "externally_public_roots_max={}\n",
                "documented_public_roots_max={}\n",
                "forbidden_reverse_edges_max={}\n"
            ),
            self.directed_root_edges_max,
            self.largest_scc_max,
            self.externally_public_roots_max,
            self.documented_public_roots_max,
            self.forbidden_reverse_edges_max,
        )
    }
}

fn check(root: &Path, audit: &Audit, report: &str) -> Result<(), String> {
    let report_path = root.join(REPORT_PATH);
    let existing_report = fs::read_to_string(&report_path)
        .map_err(|error| format!("read {}: {error}", report_path.display()))?;
    if existing_report != report {
        return Err(format!("{REPORT_PATH} is stale; run with --write"));
    }

    let baseline_path = root.join(BASELINE_PATH);
    let baseline_source = fs::read_to_string(&baseline_path)
        .map_err(|error| format!("read {}: {error}", baseline_path.display()))?;
    let baseline = Baseline::parse(&baseline_source)?;
    let mut violations = Vec::new();
    compare_max(
        "directed_root_edges",
        audit.metrics.directed_root_edges,
        baseline.directed_root_edges_max,
        &mut violations,
    );
    compare_max(
        "largest_scc",
        audit.metrics.largest_scc,
        baseline.largest_scc_max,
        &mut violations,
    );
    compare_max(
        "externally_public_roots",
        audit.metrics.externally_public_roots,
        baseline.externally_public_roots_max,
        &mut violations,
    );
    compare_max(
        "documented_public_roots",
        audit.metrics.documented_public_roots,
        baseline.documented_public_roots_max,
        &mut violations,
    );
    compare_max(
        "forbidden_reverse_edges",
        audit.metrics.forbidden_reverse_edges,
        baseline.forbidden_reverse_edges_max,
        &mut violations,
    );
    if baseline.forbidden_reverse_edges_max != 0 {
        violations.push("forbidden_reverse_edges_max must remain zero".into());
    }

    if violations.is_empty() {
        println!(
            "architecture audit passed: edges={}, largest_scc={}, public={}, documented={}, forbidden={}",
            audit.metrics.directed_root_edges,
            audit.metrics.largest_scc,
            audit.metrics.externally_public_roots,
            audit.metrics.documented_public_roots,
            audit.metrics.forbidden_reverse_edges,
        );
        Ok(())
    } else {
        Err(format!(
            "architecture budgets regressed:\n{}",
            violations.join("\n")
        ))
    }
}

fn compare_max(name: &str, actual: usize, maximum: usize, violations: &mut Vec<String>) {
    if actual > maximum {
        violations.push(format!("{name}: {actual} > budget {maximum}"));
    }
}

fn format_edges(edges: &[(String, String)]) -> String {
    edges
        .iter()
        .map(|(source, target)| format!("{source}->{target}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn write_if_changed(path: &Path, contents: &str) -> Result<(), String> {
    if fs::read_to_string(path).ok().as_deref() == Some(contents) {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    fs::write(path, contents).map_err(|error| format!("write {}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_ignores_comments_and_strings_and_reads_grouped_imports() {
        let source = r###"
            crate::real::value();
            use crate::{alpha::{One, Two}, beta as renamed, self};
            // crate::line_comment::value();
            /* crate::block_comment::value(); */
            let _ = "crate::string::value";
            let _ = r#"crate::raw_string::value"#;
        "###;
        assert_eq!(
            crate_root_references(&tokenize(source)),
            BTreeSet::from(["alpha".to_string(), "beta".to_string(), "real".to_string(),])
        );
    }

    #[test]
    fn module_parser_tracks_visibility_and_hidden_docs() {
        let source = concat!(
            "pub mod stable;\n",
            "#[doc(hidden)]\npub mod compatibility;\n",
            "pub(crate) mod internal;\n",
            "mod private;\n"
        );
        assert_eq!(
            parse_root_modules(source),
            vec![
                RootModule {
                    name: "compatibility".into(),
                    visibility: Visibility::Public,
                    doc_hidden: true,
                },
                RootModule {
                    name: "internal".into(),
                    visibility: Visibility::Crate,
                    doc_hidden: false,
                },
                RootModule {
                    name: "private".into(),
                    visibility: Visibility::Private,
                    doc_hidden: false,
                },
                RootModule {
                    name: "stable".into(),
                    visibility: Visibility::Public,
                    doc_hidden: false,
                },
            ]
        );
    }

    #[test]
    fn tarjan_orders_components_deterministically() {
        let edges = BTreeMap::from([
            ("a".into(), BTreeSet::from(["b".into()])),
            ("b".into(), BTreeSet::from(["a".into(), "c".into()])),
            ("c".into(), BTreeSet::new()),
        ]);
        assert_eq!(
            strongly_connected_components(&edges),
            vec![
                vec!["a".to_string(), "b".to_string()],
                vec!["c".to_string()]
            ]
        );
    }

    #[test]
    fn baseline_round_trips() {
        let baseline = Baseline {
            directed_root_edges_max: 42,
            largest_scc_max: 7,
            externally_public_roots_max: 12,
            documented_public_roots_max: 8,
            forbidden_reverse_edges_max: 0,
        };
        assert_eq!(Baseline::parse(&baseline.render()).unwrap(), baseline);
    }
}
