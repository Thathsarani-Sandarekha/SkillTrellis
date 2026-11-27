export const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000/api/v1";

export type Learner = {
  id: string;
  display_name: string;
  goal: string;
  skills: Record<string, number>;
  completed: string[];
  recent_topics: string[];
};
export type CareerTrack = { id: string; title: string; summary: string };
export type PathStep = {
  course_id: string; title: string; difficulty: string; topics: string[];
  status: "completed" | "ready" | "locked";
  recommendation_rank: number | null;
  missing_prerequisites: {skill: string; current: number | null; assessed: boolean; required: number}[];
  unlock_actions: string[];
};
export type LearningPath = {
  learner_id: string; track_id: string; track_title: string; track_summary: string;
  path_origin: string; ranking_origin: string; data_origin: string;
  total_steps: number; completed_steps: number; ready_steps: number; locked_steps: number;
  progress_percent: number; next_recommended_course_id: string | null;
  skill_targets: {skill: string; current: number | null; assessed: boolean; target: number; gap: number | null}[];
  steps: PathStep[];
};
export type LearnerActivity = {
  id: number; event_type: string; course_id: string | null; skill: string | null;
  numeric_value: number | null; text_value: string | null; occurred_at: string | null;
};
export type Course = {
  id: string;
  title: string;
  description: string;
  difficulty: string;
  topics: string[];
  skills: string[];
  prerequisites: Record<string, number>;
};
export type Recommendation = {
  course_id: string;
  title: string;
  description: string;
  difficulty: string;
  topics: string[];
  skills: string[];
  prerequisites: Record<string, number>;
  model_similarity: number;
  skill_gap_priority: number;
  score: number;
  explanation: string;
  score_origin: string;
  ranking_details: {
    tfidf_similarity_weight: number; skill_gap_weight: number;
    feedback_boost: number; prerequisites_satisfied: boolean;
    target_skills: { skill: string; current: number | null; assessed: boolean }[];
    preference: "helpful" | "not_interested" | null;
  };
};
export type LearnerPreference = {course_id: string; title: string; feedback: "helpful" | "not_interested"};
export type LearnerPreferences = {learner_id: string; preferences: LearnerPreference[]};
export type BlockedCourse = {
  course_id: string;
  title: string;
  relevance: number;
  missing_prerequisites: { skill: string; current: number | null; assessed: boolean; required: number }[];
};
export type RecommendationResponse = {
  learner_id: string;
  goal: string;
  ranking_method: string;
  data_origin: string;
  model_version: string;
  recommendations: Recommendation[];
  blocked_courses: BlockedCourse[];
  eligible_count: number;
};
export type Overview = {
  learners: number;
  courses: number;
  events: number;
  models: { name: string; version: string; status: string }[];
  evaluation: { status: string; reason: string };
  difficulty_counts: Record<string, number>;
  data_origin: string;
};

export type OfflineCFMetrics = {
  evaluable_users: number;
  precision_at_k: number | null;
  recall_at_k: number | null;
  ndcg_at_k: number | null;
  catalog_coverage: number | null;
  p95_latency_ms: number | null;
  cold_users: number;
  warm_users: number;
  warm_user_ndcg_at_k?: number | null;
  warm_user_recall_at_k?: number | null;
  cold_user_ndcg_at_k?: number | null;
  cold_user_recall_at_k?: number | null;
};
export type OfflineCFCatalogEligibility = {
  positive_events_in_training_catalog: number;
  positive_events_new_to_training_catalog: number;
  new_item_positive_fraction: number | null;
  distinct_future_new_course_ids: number;
  users_with_any_new_item_positive: number;
  users_with_only_new_item_positives: number;
  users_with_future_first_enrollments: number;
  users_evaluable_on_training_catalog: number;
  new_item_recommendation_evaluated: false;
};
export type OfflineCFReport = {
  status: string;
  reason?: string;
  source?: string;
  source_description?: string;
  is_real_learning_outcome: false;
  training_events?: number;
  training_users?: number;
  training_catalog_size?: number;
  model_cutoff?: string;
  model_version?: string;
  model_artifact_sha256?: string;
  serving_status?: string;
  serving_compatibility?: {
    demo_catalog_courses: number;
    research_catalog_courses: number;
    shared_course_ids: number;
    serving_ready: false;
    status: string;
  };
  hyperparameters?: { k: number; shrinkage: number; max_neighbors: number };
  windows?: Record<string, {
    evaluable_users: number;
    excluded_unknown_catalog_positives: number;
    catalog_eligibility?: OfflineCFCatalogEligibility;
    warm_users?: number;
    cold_users?: number;
    methods: Record<string, OfflineCFMetrics>;
  }>;
};

export type EvaluationMetrics = {
  precision_at_k: number | null;
  recall_at_k: number | null;
  ndcg_at_k: number | null;
  candidate_recall: number | null;
  catalog_coverage: number | null;
  intra_list_diversity: number | null;
  p50_latency_ms: number | null;
  p95_latency_ms: number | null;
  cold_start: { users: number; recall_at_k: number | null; ndcg_at_k: number | null };
};
export type EvaluationWindow = {
  window_start_exclusive: string;
  window_end_inclusive: string;
  evaluated_learners: number;
  available_learners: number;
  excluded_future_positives_not_eligible_at_cutoff: number;
  users_without_eligible_future_completions: number;
  methods: Record<string, EvaluationMetrics>;
};
export type EvaluationReport = {
  status: string;
  data_origin: string;
  is_real_platform_outcome: boolean;
  headline_warning?: string;
  reason?: string;
  k?: number;
  input_counts?: { profiles: number; events: number; courses: number };
  model_description?: string;
  protocol?: Record<string, string>;
  windows?: { validation: EvaluationWindow; test: EvaluationWindow };
};

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { cache: "no-store", ...options });
  } catch {
    throw new Error("Cannot connect to the backend. Start FastAPI on port 8000.");
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => ({ detail: response.statusText }));
    const message = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail ?? payload);
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}
export const api = {
  learners: () => request<Learner[]>("/learners"),
  careerTracks: () => request<CareerTrack[]>("/career-tracks"),
  learningPath: (id: string) => request<LearningPath>(`/learners/${encodeURIComponent(id)}/learning-path`),
  activity: (id: string) => request<LearnerActivity[]>(`/learners/${encodeURIComponent(id)}/activity`),
  changeGoal: (id: string, track_id: string) => request<Learner>(`/learners/${encodeURIComponent(id)}/career-goal`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ track_id }),
  }),
  learner: (id: string) => request<Learner>(`/learners/${encodeURIComponent(id)}`),
  courses: () => request<Course[]>("/courses"),
  recommendations: (id: string, useGroq: boolean) =>
    request<RecommendationResponse>(`/recommendations/${encodeURIComponent(id)}?k=5&use_groq=${useGroq}`),
  assessment: (id: string, skill: string, score: number) =>
    request<{ skill: string; score: number }>(`/learners/${encodeURIComponent(id)}/assessments`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ skill, score }),
    }),
  complete: (id: string, course_id: string) =>
    request<{ completed: string[] }>(`/learners/${encodeURIComponent(id)}/completions`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ course_id }),
    }),
  preferences: (id: string) => request<LearnerPreferences>(`/learners/${encodeURIComponent(id)}/preferences`),
  resetDemo: (id: string) => request<{reset: boolean}>(`/learners/${encodeURIComponent(id)}/demo-reset`, { method: "POST" }),
  feedback: (id: string, course_id: string, feedback: "helpful" | "not_interested" | "clear") =>
    request<unknown>(`/learners/${encodeURIComponent(id)}/feedback`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ course_id, feedback }),
    }),
  overview: () => request<Overview>("/admin/overview"),
  evaluation: () => request<EvaluationReport>("/admin/evaluation"),
  offlineCF: () => request<OfflineCFReport>("/admin/offline-cf"),
};
