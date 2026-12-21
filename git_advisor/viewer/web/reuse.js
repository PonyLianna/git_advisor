const element = id => document.getElementById(id);
const form = element('reuse-form');
const status = element('status');
const revision = element('revision');
const exampleSelect = element('example');
const run = element('run');
let examples = [];
let packet = null;

async function request(path, plan) {
  const options = plan ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(plan),
  } : {};
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Could not load evidence.');
  return result;
}

function label(tag, text, className = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function candidateCard(candidate) {
  const card = label('li', '', 'candidate');
  const badges = label('div', '', 'badges');
  const binding = candidate.binding;
  const returns = { matches: ['Return annotation fits', 'passed'], mismatch: ['Return mismatch', 'failed'],
    unknown: ['Return shape uncertain', 'unknown'], unconstrained: ['Any return accepted', ''] };
  const behavior = { passed: ['Behavior verified', 'passed'], failed: ['Behavior failed', 'failed'],
    untested: ['Behavior untested', ''] };
  const [returnLabel, returnClass] = returns[candidate.return_check];
  const [behaviorLabel, behaviorClass] = behavior[candidate.behavior.status];
  badges.append(label('span', binding.compatible ? 'Call binds' : 'Call mismatch', `badge ${binding.compatible ? 'passed' : 'failed'}`),
    label('span', returnLabel, `badge ${returnClass}`), label('span', behaviorLabel, `badge ${behaviorClass}`));
  card.append(label('h3', candidate.name), label('code', `${candidate.path}:${candidate.line}`, 'location'),
    label('code', `${candidate.name}${candidate.signature}`, 'signature'), badges);
  if (candidate.behavior.detail) card.append(label('p', candidate.behavior.detail));
  if (candidate.description) card.append(label('p', candidate.description));
  if (binding.reason) card.append(label('p', `Call check · ${binding.reason}`));
  if (binding.variadic_keywords.length) {
    card.append(label('p', `Forwarded via **kwargs · ${binding.variadic_keywords.join(', ')}`));
  }
  if (candidate.anchor_hops !== null) {
    card.append(label('p', candidate.anchor_hops === 0 ? 'Defined in the target file' :
      `${candidate.anchor_hops} call or import hops from the target file`));
  }
  if (candidate.callers.length) {
    card.append(label('p', `${candidate.caller_count} indexed caller${candidate.caller_count === 1 ? '' : 's'}`));
    const list = document.createElement('ul');
    for (const caller of candidate.callers) {
      list.append(label('li', `${caller.path}:${caller.line} · ${caller.symbol} (${caller.method})`));
    }
    card.append(list);
  } else {
    card.append(label('p', 'No caller resolved in this snapshot.'));
  }
  return card;
}

function render(result) {
  const coverage = result.coverage;
  element('coverage').replaceChildren(label('code', `Commit ${result.base_sha}`),
    label('span', `${coverage.callables} Python functions checked for relevance · ${coverage.matched} candidates evaluated`),
    label('span', `${coverage.fits} fit the call contract · ${coverage.uncertain} uncertain · ${coverage.rejected} rejected`));
  const passed = result.candidates.filter(row => row.behavior.status === 'passed').map(row => row.name);
  const failed = result.rejected.filter(row => row.behavior.status === 'failed').map(row => row.name);
  if (passed.length || failed.length) {
    const probe = label('div', '', 'badges');
    for (const name of passed) probe.append(label('span', `${name} passed`, 'badge passed'));
    for (const name of failed) probe.append(label('span', `${name} failed`, 'badge failed'));
    element('coverage').append(probe);
  }
  status.textContent = result.candidates.length ? `Showing ${result.candidates.length} candidates. Caller locations come from static graph analysis.` :
    'No suitable candidates surfaced. Try revising the behavior or call contract.';
  if (result.plan.anchor && !result.anchor_found) {
    element('coverage').append(label('span', `Target file was outside the indexed graph: ${result.plan.anchor}`));
  }
  if (coverage.skipped_file_count) {
    element('coverage').append(label('span', `Skipped ${coverage.skipped_file_count} of ${coverage.python_files} Python files. See the evidence JSON for details.`));
  }
  element('candidates').replaceChildren(...result.candidates.map(candidateCard));
  element('rejected').replaceChildren(...result.rejected.map(candidateCard));
  element('rejected-summary').textContent = `Rejected candidates (${result.rejected.length} shown)`;
  element('rejected-section').hidden = !result.rejected.length;
  element('rejected-section').open = result.rejected.some(row => row.behavior.status === 'failed');
  element('results').hidden = false;
  element('export-actions').hidden = false;
  packet = result;
  element('packet').value = JSON.stringify(result, null, 2);
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  const plan = { revision: revision.value, intent: element('intent').value,
    anchor: element('anchor').value.trim() || null, positional: element('positional').valueAsNumber,
    keywords: element('keywords').value.split(',').map(name => name.trim()).filter(Boolean),
    return_shape: element('return-shape').value };
  run.disabled = true;
  packet = null;
  status.textContent = 'Checking call contracts and graph evidence…';
  element('results').hidden = true;
  element('export-actions').hidden = true;
  try {
    render(await request('/api/reuse', plan));
  } catch (error) {
    status.textContent = error.message;
  } finally {
    run.disabled = false;
  }
});

function loadExample() {
  if (exampleSelect.value === '') return;
  const { plan } = examples[Number(exampleSelect.value)];
  revision.value = plan.revision;
  element('intent').value = plan.intent;
  element('anchor').value = plan.anchor || '';
  element('positional').value = plan.positional;
  element('keywords').value = plan.keywords.join(', ');
  element('return-shape').value = plan.return_shape;
}

exampleSelect.addEventListener('change', loadExample);
form.addEventListener('input', event => {
  if (event.target !== exampleSelect) exampleSelect.value = '';
});

element('copy').addEventListener('click', async () => {
  if (!packet) return;
  try {
    await navigator.clipboard.writeText(element('packet').value);
    status.textContent = 'Evidence copied. Paste it into your assistant chat to discuss the results.';
  } catch {
    element('json-section').open = true;
    element('packet').focus();
    element('packet').select();
    status.textContent = 'Evidence selected. Press Ctrl+C to copy it.';
  }
});

element('download').addEventListener('click', () => {
  if (!packet) return;
  const url = URL.createObjectURL(new Blob([element('packet').value], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `reuse-${packet.base_sha.slice(0, 12)}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

async function init() {
  try {
    const index = await request('/api/index');
    element('source-name').textContent = index.source || 'No repository connected';
    if (!index.revisions.length) {
      status.textContent = 'Connect a repository in Project Graph to analyze a commit.';
      return;
    }
    element('source-dot').classList.add('connected');
    for (const commit of index.revisions) {
      revision.add(new Option(`${commit.sha.slice(0, 9)} · ${commit.subject || 'Commit'}`, commit.sha));
    }
    run.disabled = false;
    status.textContent = 'Enter the behavior and call contract to see the available evidence.';
    ({ examples } = await request('/api/reuse/examples'));
    for (const [index, example] of examples.entries()) exampleSelect.add(new Option(example.label, index));
    element('example-control').hidden = !examples.length;
    const requested = new URLSearchParams(location.search).get('example');
    const matching = examples.findIndex(example => example.label === requested);
    if (matching >= 0) {
      exampleSelect.value = matching;
      loadExample();
      form.requestSubmit();
    }
  } catch (error) {
    status.textContent = error.message;
  }
}

init();
