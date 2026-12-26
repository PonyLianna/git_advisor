const fs = require("node:fs");
const path = require("node:path");
const ts = require(require.resolve("typescript", {
  paths: [__dirname, process.cwd(), path.join(process.cwd(), "frontend")],
}));

const contents = JSON.parse(fs.readFileSync(0, "utf8"));
const root = "/__git-advisor_source__/";
const sourcePaths = new Map(Object.keys(contents).map((path) => [root + path, path]));
const directories = new Set(["/"]);
for (const name of sourcePaths.keys()) {
  for (let end = name.lastIndexOf("/"); end > 0; end = name.lastIndexOf("/", end - 1)) {
    directories.add(name.slice(0, end));
  }
}

const options = {
  target: ts.ScriptTarget.Latest,
  module: ts.ModuleKind.ESNext,
  moduleResolution: ts.ModuleResolutionKind.Bundler,
  jsx: ts.JsxEmit.Preserve,
  noLib: true,
  types: [],
};
const host = ts.createCompilerHost(options);
Object.assign(host, {
  getCurrentDirectory: () => root.slice(0, -1),
  useCaseSensitiveFileNames: () => true,
  getCanonicalFileName: (name) => name,
  readFile: (name) => contents[sourcePaths.get(name)],
  fileExists: (name) => sourcePaths.has(name),
  directoryExists: (name) => directories.has(name.replace(/\/$/, "") || "/"),
  realpath: (name) => name,
});
host.getSourceFile = (name, languageVersion) => {
  const source = host.readFile(name);
  return source === undefined ? undefined : ts.createSourceFile(name, source, languageVersion, true);
};

const program = ts.createProgram([...sourcePaths.keys()], options, host);
const checker = program.getTypeChecker();
const sources = program.getSourceFiles().filter((source) => sourcePaths.has(source.fileName));
const declarations = new Map();
const result = { symbols: [], calls: [], imports: [], requests: [], diagnostics: [] };

function point(node) {
  const source = node.getSourceFile();
  const { line } = source.getLineAndCharacterOfPosition(node.getStart(source));
  return { path: sourcePaths.get(source.fileName), line: line + 1 };
}

function text(node) {
  return node && (ts.isStringLiteralLike(node) || ts.isIdentifier(node)) ? node.text : undefined;
}

function literal(node) {
  return node && ts.isStringLiteralLike(node) ? node.text : undefined;
}

function property(object, name) {
  if (!object || !ts.isObjectLiteralExpression(object)) return undefined;
  const entry = object.properties.find((candidate) =>
    ts.isPropertyAssignment(candidate) && text(candidate.name) === name);
  return entry?.initializer;
}

function declare(node, owner) {
  let kind;
  if (ts.isClassDeclaration(node)) {
    kind = "class";
  } else if (ts.isFunctionDeclaration(node) || ts.isMethodDeclaration(node)) {
    kind = "function";
  } else if (ts.isVariableDeclaration(node) && node.initializer &&
             (ts.isArrowFunction(node.initializer) || ts.isFunctionExpression(node.initializer))) {
    kind = "function";
  }
  const name = text(node.name);
  if (kind && name) {
    const symbol = { ...point(node), name: owner ? `${owner}.${name}` : name, kind, owner };
    declarations.set(node, symbol);
    result.symbols.push(symbol);
    owner = symbol.name;
  }
  ts.forEachChild(node, (child) => declare(child, owner));
}

function resolveCall(expression) {
  const reference = ts.isPropertyAccessExpression(expression) ? expression.name : expression;
  let symbol = checker.getSymbolAtLocation(reference);
  if (symbol && symbol.flags & ts.SymbolFlags.Alias) symbol = checker.getAliasedSymbol(symbol);
  for (const declaration of symbol?.declarations ?? []) {
    const target = declarations.get(declaration);
    if (target) return target;
  }
  return undefined;
}

function readRequest(call, owner) {
  const fn = call.expression;
  const name = text(ts.isPropertyAccessExpression(fn) ? fn.name : fn);
  let method;
  let url;
  if (name === "fetch") {
    const override = property(call.arguments[1], "method");
    method = override ? literal(override) : "GET";
    url = literal(call.arguments[0]);
  } else if (name === "__request" || name === "request") {
    const config = call.arguments.find((arg) => property(arg, "url") && property(arg, "method"));
    if (!config) return;
    method = literal(property(config, "method"));
    url = literal(property(config, "url"));
  } else if (ts.isPropertyAccessExpression(fn) && text(fn.expression) === "axios" &&
             ["get", "post", "put", "patch", "delete", "head", "options"].includes(name)) {
    method = name;
    url = literal(call.arguments[0]);
  } else {
    return;
  }
  if (method && url) {
    result.requests.push({ ...point(call), owner, method: method.toUpperCase(), url });
  } else {
    result.diagnostics.push({ ...point(call), kind: "unresolved_request", detail: "Dynamic HTTP method or path" });
  }
}

function link(node, owner) {
  owner = declarations.get(node)?.name ?? owner;
  if ((ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) && node.moduleSpecifier) {
    const specifier = literal(node.moduleSpecifier);
    if (specifier) {
      const found = ts.resolveModuleName(specifier, node.getSourceFile().fileName, options, host).resolvedModule;
      const path = sourcePaths.get(found?.resolvedFileName);
      if (path) result.imports.push({ ...point(node), target: path });
    }
  } else if (ts.isCallExpression(node)) {
    const target = resolveCall(node.expression);
    if (target) result.calls.push({ ...point(node), owner, target });
    readRequest(node, owner);
  }
  ts.forEachChild(node, (child) => link(child, owner));
}

for (const source of sources) declare(source, null);
for (const source of sources) {
  link(source, null);
  for (const diagnostic of program.getSyntacticDiagnostics(source)) {
    const { line } = source.getLineAndCharacterOfPosition(diagnostic.start ?? 0);
    result.diagnostics.push({ path: sourcePaths.get(source.fileName), line: line + 1,
      kind: "syntax_error", detail: ts.flattenDiagnosticMessageText(diagnostic.messageText, " ") });
  }
}
process.stdout.write(JSON.stringify(result));
