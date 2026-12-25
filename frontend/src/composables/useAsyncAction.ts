import { ref } from "vue";

/** Uniform loading + status/error state wrapper for async API actions. */
export function useAsyncAction() {
  const loading = ref(false);
  const status = ref("");
  const isError = ref(false);

  async function run<T>(
    pendingLabel: string,
    task: () => Promise<T>,
    doneLabel?: (result: T) => string,
  ): Promise<T | undefined> {
    loading.value = true;
    isError.value = false;
    status.value = pendingLabel;
    try {
      const result = await task();
      if (doneLabel) status.value = doneLabel(result);
      return result;
    } catch (error) {
      status.value = (error as Error).message;
      isError.value = true;
      return undefined;
    } finally {
      loading.value = false;
    }
  }

  return { loading, status, isError, run };
}
