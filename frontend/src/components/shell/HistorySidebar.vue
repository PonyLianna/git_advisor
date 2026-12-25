<script setup lang="ts">
import { ref } from "vue";
import { api } from "../../api/client";
import { useViewerStore } from "../../stores/viewer";
import StatusBadge from "../common/StatusBadge.vue";

const store = useViewerStore();

const repository = ref("");
const gitRef = ref("HEAD");
const limit = ref(30);
const paths = ref("");
const statusMsg = ref("");
const statusErr = ref(false);
const submitting = ref(false);

async function submitConnect(): Promise<void> {
  if (!repository.value.trim()) return;
  submitting.value = true;
  statusErr.value = false;
  statusMsg.value = "Starting index…";
  try {
    const result = await api.post<{ status: string }>("/api/connect", {
      source: repository.value.trim(),
      ref: gitRef.value.trim() || "HEAD",
      paths: paths.value.split(",").map((s) => s.trim()).filter(Boolean),
      limit: Number(limit.value) || null,
    });
    statusMsg.value = result.status === "running" ? "Indexing in background…" : "Index finished.";
    await store.pollJob((msg, isErr) => {
      statusMsg.value = msg;
      statusErr.value = Boolean(isErr);
    });
  } catch (error) {
    statusMsg.value = (error as Error).message;
    statusErr.value = true;
  } finally {
    submitting.value = false;
  }
}

function formatDate(ts?: number): string {
  return ts ? new Date(ts * 1000).toLocaleDateString() : "";
}
</script>

<template>
  <aside class="sidebar" :class="{ open: store.sidebarOpen }" aria-label="Commit history">
    <section v-if="store.connectOpen" style="margin-bottom: 16px">
      <h2>Connect repository</h2>
      <form @submit.prevent="submitConnect">
        <label for="repository">Repository path or URL</label>
        <input id="repository" v-model="repository" required placeholder="C:\Projects\app or https://…" autocomplete="off" />

        <div class="form-row" style="margin-top: 8px">
          <div>
            <label for="ref">Git ref</label>
            <input id="ref" v-model="gitRef" autocomplete="off" />
          </div>
          <div>
            <label for="limit">Revisions</label>
            <input id="limit" v-model.number="limit" type="number" min="1" />
          </div>
        </div>

        <label for="paths" style="margin-top: 8px">Include paths (optional)</label>
        <input id="paths" v-model="paths" placeholder="backend, frontend/src" autocomplete="off" />

        <button class="button primary" style="margin-top: 8px; width: 100%" type="submit" :disabled="submitting">
          Index repository
        </button>
      </form>
      <p v-if="statusMsg" class="status" :class="{ error: statusErr }" style="margin-top: 6px">{{ statusMsg }}</p>
      <hr />
    </section>

    <div class="row" style="margin-bottom: 8px">
      <h2 class="grow" style="margin: 0">Commit history</h2>
      <StatusBadge :label="String(store.revisions.length)" tone="muted" />
    </div>

    <ol v-if="store.revisions.length" class="timeline">
      <li v-for="item in store.revisions" :key="item.sha">
        <button
          type="button"
          :class="{ active: item.sha === store.revision }"
          :title="item.subject || 'Untitled commit'"
          @click="store.loadGraph(item.sha)"
        >
          <div class="commit-title">{{ item.subject || "Untitled commit" }}</div>
          <small>{{ item.sha.slice(0, 7) }} · {{ formatDate(item.timestamp) }}</small>
        </button>
      </li>
    </ol>
    <div v-else class="empty">Connect a repository to browse its revisions.</div>
  </aside>
</template>
