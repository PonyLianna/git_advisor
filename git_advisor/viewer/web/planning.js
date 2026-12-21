const element = id => document.getElementById(id);
const field = (container, name) => container.querySelector(`[data-field="${name}"]`);
const statusLine = element('planning-status');
const base = element('base');
const compareButton = element('compare');
let current = null;

async function request(path, body) {
  const options = body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Could not load planning evidence.');
  return data;
}

function node(tag, content = '', className = '') {
  const child = document.createElement(tag);
  child.textContent = content;
  if (className) child.className = className;
  return child;
}

function list(items) {
  const ul = node('ul');
  ul.append(...items.map(item => node('li', item)));
  return ul;
}

const lines = value => value.split('\n').map(line => line.trim()).filter(Boolean);

function setPlans(plans) {
  const host = element('plan-inputs');
  host.replaceChildren();
  for (const [i, plan] of plans.entries()) {
    const block = element('plan-template').content.cloneNode(true);
    block.querySelector('legend').textContent = `Alternative ${i + 1}`;
    for (const key of ['id', 'intent', 'anchor', 'focus']) field(block, key).value = plan[key] || (key === 'focus' ? 'both' : '');
    field(block, 'planned_paths').value = (plan.planned_paths || []).join('\n');
    if (plan.declarations?.length) {
      const declared = field(block, 'declarations');
      declared.value = JSON.stringify(plan.declarations, null, 2);
      declared.closest('details').open = true;
    }
    if (plan.reuse) {
      const intent = field(block, 'reuse-intent');
      intent.closest('details').open = true;
      intent.value = plan.reuse.intent;
      field(block, 'positional').value = plan.reuse.positional;
      field(block, 'return_shape').value = plan.reuse.return_shape;
      field(block, 'keywords').value = plan.reuse.keywords.join(', ');
    }
    host.append(block);
  }
}

function formData() {
  const alternatives = Array.from(element('plan-inputs').children, block => {
    const reuseIntent = field(block, 'reuse-intent').value.trim();
    const reuse = reuseIntent ? { intent: reuseIntent, positional: field(block, 'positional').valueAsNumber,
      return_shape: field(block, 'return_shape').value,
      keywords: field(block, 'keywords').value.split(',').map(value => value.trim()).filter(Boolean) } : null;
    const plan = { id: field(block, 'id').value, intent: field(block, 'intent').value, anchor: field(block, 'anchor').value,
      planned_paths: lines(field(block, 'planned_paths').value), focus: field(block, 'focus').value, reuse };
    const raw = field(block, 'declarations').value.trim();
    if (raw) {
      try {
        plan.declarations = JSON.parse(raw);
      } catch {
        throw new Error(`Enter valid graph-change JSON for ${plan.id}.`);
      }
    }
    return plan;
  });
  return { base_sha: base.value, scope: element('scope').value,
    task: { id: element('task-id').value, intent: element('task-intent').value,
      acceptance_checks: lines(element('acceptance').value) }, alternatives };
}

function metric(title, value) {
  const cell = node('div', '', 'metric');
  cell.append(node('strong', value), node('span', title));
  return cell;
}

function forecastView(forecast) {
  const metrics = node('div', '', 'metrics');
  const head = forecast.predictions.hurdle;
  metrics.append(metric('History-based movement estimate', `${Math.round(head.movement_probability * 100)}%`),
    metric(head.interval_calibration_cases ? '90% historical interval · graph facts' : 'Uncalibrated range · graph facts',
      `${head.size_interval[0]}–${head.size_interval[1]}`));
  return metrics;
}

function declaredView(declared, estimate, cycles = []) {
  const section = node('section');
  section.append(node('h4', 'Declared structural effects'), node('p', `${declared.declared_count} graph facts projected if the plan is carried out.`));
  if (estimate?.status === 'available') {
    section.append(node('p', `${estimate.residual_median} additional facts estimated from ${estimate.support} scope-matched changes.`));
  } else if (estimate?.status === 'insufficient_analogues') {
    section.append(node('p', `Additional effects uncertain · ${estimate.support} scope-matched changes.`));
  }
  const endpoint = ref => `${ref.path}::${ref.name}`;
  if (cycles.length) {
    section.append(node('h4', 'Projected call cycles'));
    for (const cycle of cycles) {
      section.append(list(cycle.calls.map(call => `${endpoint(call.source)} → ${endpoint(call.target)} · ${
        call.origin === 'indexed' ? `${call.path}:${call.line}` : 'declared call'}`)));
    }
  }
  function describe(operation) {
    return operation.node ? `${operation.change} ${operation.node.kind} ${endpoint(operation.node)}` :
      `${operation.change} ${endpoint(operation.source)} ${operation.relation} ${endpoint(operation.target)}`;
  }
  const details = node('details');
  details.open = Boolean(declared.rejected.length);
  details.append(node('summary', 'View graph operations'), list([
    ...declared.facts.map(row => `${describe(row.operation)} · ${row.provenance.replaceAll('_', ' ')}`),
    ...declared.rejected.map(row => `${describe(row.operation)} · ${row.reason.replaceAll('_', ' ')}`),
  ]));
  section.append(details);
  return section;
}

function pathView(impact) {
  const section = node('section');
  section.append(node('h4', 'Related files to review'));
  if (impact.status !== 'available' || !impact.modules.length) {
    section.append(node('p', impact.status === 'available' ? 'No additional linked files in range.' : 'Anchor is outside the indexed files.'));
    return section;
  }
  for (const module of impact.modules) {
    const path = node('details');
    const sides = module.sides.map(side => side === 'dependent' ? 'caller side' : 'dependency side').join(' / ');
    path.append(node('summary', `${module.path} · ${sides || 'mixed path'}`));
    path.append(list(module.evidence.map(hop => `${hop.relation} · ${hop.direction} · ${hop.evidence_path}:${hop.line}`)));
    section.append(path);
  }
  return section;
}

function renderAlternative(plan, evidence) {
  const panel = node('article', '', 'result-panel plan-evidence');
  panel.append(node('h3', plan.id), node('p', plan.intent));
  if (evidence.forecast) panel.append(forecastView(evidence.forecast));
  if (evidence.declared_structure) {
    panel.append(declaredView(evidence.declared_structure, evidence.forecast?.residual_forecast, evidence.projected_call_cycles));
  }
  const edits = node('section');
  const pathStatus = { indexed: 'indexed', absent_at_base: 'absent from base index', outside_index: 'outside index scope' };
  edits.append(node('h4', 'Declared edits'), list(evidence.declared_paths.map(path => `${path.path} · ${pathStatus[path.status]}`)));
  panel.append(edits);
  if (evidence.reuse.status !== 'not_requested') {
    const reuse = node('section');
    reuse.append(node('h4', 'Reuse candidates'));
    if (evidence.reuse.status === 'available') {
      const candidates = evidence.reuse.evidence.candidates.slice(0, 3);
      reuse.append(candidates.length ? list(candidates.map(candidate => `${candidate.name} · ${candidate.path}:${candidate.line} · ${candidate.behavior.status}`)) :
        node('p', 'No matching helper surfaced.'));
    } else {
      reuse.append(node('p', evidence.reuse.reason));
    }
    panel.append(reuse);
  }
  panel.append(pathView(evidence.impact));
  return panel;
}

function renderDecision(decision) {
  const card = element('saved-decision');
  card.hidden = !decision;
  element('decision-form').hidden = Boolean(decision);
  if (decision) {
    card.replaceChildren(node('strong', `${decision.choice || 'Defer'} · ${decision.author}`), node('p', decision.rationale),
      node('p', 'Next checks'), list(decision.next_checks));
  }
  element('packet-text').value = JSON.stringify(current, null, 2);
}

function render(response, fillForm = false) {
  resetOptimization();
  current = response;
  const { packet, packet_id, decision } = response;
  const { request: plan, repository, forecast } = packet;
  if (fillForm) {
    if (![...base.options].some(option => option.value === plan.base_sha)) {
      base.add(new Option(`${plan.base_sha.slice(0, 9)} · Saved packet base`, plan.base_sha));
    }
    base.value = plan.base_sha;
    element('scope').value = plan.scope;
    element('task-id').value = plan.task.id;
    element('task-intent').value = plan.task.intent;
    element('acceptance').value = plan.task.acceptance_checks.join('\n');
    setPlans(plan.alternatives);
  }
  const summary = element('packet-summary');
  summary.replaceChildren(node('strong', plan.task.intent), node('code', `Base ${repository.base_sha}`, 'base-commit'),
    node('span', forecast.status === 'available' ? `${forecast.common.training_movers} graph-moving transitions out of ${forecast.common.training_transitions} · ${forecast.common.scope}` : forecast.reason));
  if (forecast.basis) summary.append(node('span', forecast.basis));
  if (repository.diagnostic_count) summary.append(node('span', `${repository.diagnostic_count} graph diagnostics. See the packet for details.`));
  const evidenceById = new Map(packet.alternatives.map(alternative => [alternative.id, alternative]));
  element('plan-results').replaceChildren(...plan.alternatives.map(alternative => renderAlternative(alternative, evidenceById.get(alternative.id))));
  const choice = element('choice');
  choice.replaceChildren(new Option('Choose an alternative', ''), ...plan.alternatives.map(alternative => new Option(alternative.id, alternative.id)),
    new Option('Defer for more evidence', '_defer'));
  element('rationale').value = '';
  element('next-checks').value = plan.task.acceptance_checks.join('\n');
  renderDecision(decision);
  element('packet-section').hidden = false;
  element('setup').open = false;
  history.replaceState(null, '', `/planning?packet=${encodeURIComponent(packet_id)}`);
  statusLine.textContent = decision ? `Recorded choice · ${decision.choice || 'Deferred'} · ${decision.author}` :
    'Evidence saved locally. Record a choice or defer for more evidence.';
}

element('planning-form').addEventListener('submit', async event => {
  event.preventDefault();
  compareButton.disabled = true;
  statusLine.textContent = 'Comparing both plans on the selected commit…';
  try {
    render(await request('/api/planning/compare', formData()));
  } catch (error) {
    statusLine.textContent = error.message;
  } finally {
    compareButton.disabled = false;
  }
});

let optimization = null;
const scenarioColors = ['#6de2cb', '#ffbb79', '#b9a5ff', '#f390ba'];

function resetOptimization() {
  optimization = null;
  element('optimizer-results').hidden = true;
  element('optimizer-save').disabled = true;
  element('optimizer-status').textContent = '';
  element('optimizer-target').value = '';
}

function drawOptimization() {
  const canvas = element('optimizer-plot');
  if (!optimization || !canvas.clientWidth || !canvas.clientHeight) return;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  const context = canvas.getContext('2d');
  if (!context) return;
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  const nodes = [{ name: 'Base', xyz: optimization.base.xyz, color: '#e1e7ef' }];
  if (optimization.target.vector.some((value, i) => value !== optimization.base.vector[i])) {
    nodes.push({ name: 'Target', xyz: optimization.target.xyz, color: '#a0aebd' });
  }
  optimization.alternatives.forEach((row, i) => {
    if (row.xyz) nodes.push({ name: row.id, xyz: row.xyz, color: scenarioColors[i] });
  });
  const angle = element('optimizer-yaw').valueAsNumber * Math.PI / 180;
  const project = xyz => {
    const [x, y, z] = xyz.map((value, i) => value - nodes[0].xyz[i]);
    const u = x * Math.cos(angle) - z * Math.sin(angle);
    const depth = x * Math.sin(angle) + z * Math.cos(angle);
    return [u, -(y * .9 + depth * .35)];
  };
  const plane = nodes.map(({ xyz }) => project(xyz));
  const radiusX = Math.max(.01, ...plane.map(([x]) => Math.abs(x)));
  const radiusY = Math.max(.01, ...plane.map(([, y]) => Math.abs(y)));
  const scale = Math.min(Math.max(1, width / 2 - 75) / radiusX, Math.max(1, height / 2 - 30) / radiusY);
  const start = [width / 2, height / 2];
  const labels = [];
  context.lineWidth = 1.5;
  context.font = '12px system-ui';
  nodes.forEach(({ name, color }, i) => {
    const x = start[0] + plane[i][0] * scale;
    const y = start[1] + plane[i][1] * scale;
    context.strokeStyle = color;
    context.fillStyle = color;
    context.beginPath();
    context.moveTo(...start);
    context.lineTo(x, y);
    context.stroke();
    context.beginPath();
    context.arc(x, y, 4.5, 0, 2 * Math.PI);
    context.fill();
    const labelX = Math.max(4, Math.min(x + 8, width - context.measureText(name).width - 5));
    labels.push({ name, color, x: labelX, y });
  });
  labels.sort((a, b) => a.y - b.y);
  for (let i = 0; i < labels.length; i++) {
    labels[i].y = Math.max(i ? labels[i - 1].y + 15 : 15, labels[i].y);
  }
  for (let i = labels.length - 1; i >= 0; i--) {
    labels[i].y = Math.min(i === labels.length - 1 ? height - 8 : labels[i + 1].y - 15, labels[i].y);
    context.fillStyle = labels[i].color;
    context.fillText(labels[i].name, labels[i].x, labels[i].y);
  }
}

function renderOptimization(result) {
  optimization = result;
  const cards = result.alternatives.map((row, i) => {
    const card = node('article', '', 'result-panel optimizer-card');
    card.style.setProperty('--scenario-color', scenarioColors[i]);
    const title = result.best.includes(row.id) ? `${row.id} · Best score` : row.id;
    card.append(node('h3', title));
    if (row.status !== 'projected') {
      card.append(node('p', row.reason));
      return card;
    }
    const score = row.objective_score === null ? 'Unavailable' : row.objective_score.toFixed(2);
    card.append(node('p', `Score ${score} · Target distance ${row.metrics.embedding_distance.toFixed(2)}`),
      node('p', `${row.metrics.changed_facts} projected facts · ${row.metrics.cross_file_additions} new cross-file dependencies`));
    const support = row.forecast.support;
    card.append(node('p', row.metrics.residual_median === null ? `Additional changes unestimated · ${support} historical matches` :
      `Historical estimate of ${row.metrics.residual_median} additional facts · ${support} matches`));
    const prior = row.scope_size_prior;
    if (prior.observed_range) {
      card.append(node('p', `Earlier changes within this file budget · median ${prior.median_observed_total} facts · range ${prior.observed_range.join('–')}`));
    }
    const evidence = row.graph_evidence;
    if (evidence && (evidence.unrepresented_paths.length || evidence.diagnostics.length || evidence.boundary_dependency_count)) {
      const details = node('details');
      const items = [
        ...evidence.unrepresented_paths.map(path => `No indexed file node for ${path}`),
        ...evidence.diagnostics.map(item => `${item.path}:${item.line} · ${item.kind.replaceAll('_', ' ')}`),
        ...evidence.boundary_dependencies.map(hop => `${hop.from} → ${hop.target} · ${hop.relation}, ${hop.direction} · ${hop.evidence_path}:${hop.line}`),
      ];
      details.append(node('summary', `Graph coverage · ${evidence.boundary_dependency_count} dependencies cross the scope boundary`), list(items));
      card.append(details);
    }
    if (row.review_paths.modules.length) {
      const details = node('details');
      details.append(node('summary', 'Files to review in the projected graph'), list(row.review_paths.modules.map(item => item.path)));
      card.append(details);
    }
    return card;
  });
  const message = result.status === 'insufficient_history_for_objective' ? 'Ranking requires comparable historical forecasts for all eligible plans.' :
    result.status === 'no_eligible_scenarios' ? 'Check the rejected alternatives below.' :
      `${result.status === 'tied' ? 'Tied best score' : 'Best score'} · ${result.best.join(', ')}. Lower is better.`;
  const recommendation = result.recommendation;
  const reasons = {
    no_unique_score_leader: 'There is no sole score leader.',
    only_one_projected_plan: 'Only one plan could be scored.',
    ranking_sensitive_to_weights: 'Small changes to objective weights can change the leader.',
    incomplete_graph_evidence: 'Some planned files have graph coverage issues. Review the details below.',
  };
  let evidenceMessage = '';
  if (recommendation) {
    evidenceMessage = recommendation.preferred
      ? `${recommendation.preferred} leads throughout the ±${Math.round(recommendation.weight_tolerance * 100)}% weight ranges.`
      : `Review required. ${recommendation.reasons.map(reason => reasons[reason]).join(' ')}`;
  }
  element('optimizer-status').textContent = `${message} ${evidenceMessage}`;
  element('optimizer-cards').replaceChildren(...cards);
  element('optimizer-results').hidden = false;
  element('optimizer-save').disabled = false;
  drawOptimization();
}

element('optimizer-form').addEventListener('submit', async event => {
  event.preventDefault();
  const packet = current;
  const button = event.submitter;
  const weights = Object.fromEntries([...event.currentTarget.querySelectorAll('[data-weight]')]
    .map(input => [input.dataset.weight, input.valueAsNumber]));
  const target = element('optimizer-target').value.trim();
  button.disabled = true;
  optimization = null;
  element('optimizer-results').hidden = true;
  element('optimizer-save').disabled = true;
  element('optimizer-status').textContent = 'Projecting graph edits…';
  try {
    const result = await request('/api/planning/optimize-embedding', { packet_id: packet.packet_id,
      objective: target ? { weights, target_sha: target } : { weights } });
    if (current === packet) renderOptimization(result);
  } catch (error) {
    if (current === packet) element('optimizer-status').textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

element('optimizer-save').addEventListener('click', () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(optimization, null, 2)], { type: 'application/json' }));
  const link = node('a');
  link.href = url;
  link.download = `embedding-${optimization.base.sha.slice(0, 12)}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
element('optimizer-yaw').addEventListener('input', drawOptimization);
new ResizeObserver(drawOptimization).observe(element('optimizer-plot'));

element('decision-form').addEventListener('submit', async event => {
  event.preventDefault();
  const button = event.submitter;
  const selected = current;
  button.disabled = true;
  try {
    const choice = element('choice').value;
    const decision = await request('/api/planning/decision', { packet_id: selected.packet_id,
      choice: choice === '_defer' ? null : choice, rationale: element('rationale').value,
      next_checks: lines(element('next-checks').value) });
    if (current === selected) {
      current.decision = decision;
      renderDecision(decision);
      statusLine.textContent = `Recorded choice · ${decision.choice || 'Deferred'} · ${decision.author}`;
    }
  } catch (error) {
    statusLine.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

element('copy-packet').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(element('packet-text').value);
    statusLine.textContent = 'Evidence copied for Codex.';
  } catch {
    element('packet-json').open = true;
    element('packet-text').select();
    statusLine.textContent = 'Evidence selected. Press Ctrl+C to copy it.';
  }
});

element('save-packet').addEventListener('click', () => {
  const url = URL.createObjectURL(new Blob([element('packet-text').value], { type: 'application/json' }));
  const link = node('a');
  link.href = url;
  link.download = `plans-${current.packet_id.slice(0, 12)}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

async function init() {
  setPlans([{ id: 'plan-a' }, { id: 'plan-b' }]);
  try {
    const index = await request('/api/index');
    element('source-name').textContent = index.source || 'No repository connected';
    if (index.revisions.length) element('source-dot').classList.add('connected');
    for (const commit of index.revisions) base.add(new Option(`${commit.sha.slice(0, 9)} · ${commit.subject || 'Commit'}`, commit.sha));
    compareButton.disabled = !index.revisions.length;
    statusLine.textContent = index.revisions.length ? 'Select a commit and enter two alternatives.' : 'Connect a repository from Project Graph.';
    const saved = new URLSearchParams(location.search).get('packet');
    if (saved) render(await request(`/api/planning/packet?id=${encodeURIComponent(saved)}`), true);
  } catch (error) {
    statusLine.textContent = error.message;
  }
}

init();
