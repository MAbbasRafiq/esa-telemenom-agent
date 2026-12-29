import { getApiBase } from "../api";
import type { EvalScope, EvaluationResponse } from "./types";

export async function fetchEvaluation(scope: EvalScope): Promise<EvaluationResponse> {
  const response = await fetch(`${getApiBase()}/evaluation?scope=${scope}`);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      detail = ((await response.json()) as { detail?: string }).detail ?? detail;
    } catch {
      // keep default
    }
    throw new Error(detail);
  }
  return (await response.json()) as EvaluationResponse;
}
