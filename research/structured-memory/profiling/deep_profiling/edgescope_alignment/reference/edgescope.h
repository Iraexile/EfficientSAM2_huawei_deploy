/*
 * edgescope.h — SAM2 on-device runtime: public C ABI (interface contract v1)
 *
 * This header is the ONLY surface the iOS (Swift) and Android (Kotlin/JNI)
 * frontends may depend on. Everything under core/src is private.
 *
 * Contract rules (see docs/CONTRACT.md for full semantics and JSON schemas):
 *   - Pure C ABI. No C++ types, no exceptions cross this boundary.
 *   - All functions return edgescope_status unless documented otherwise.
 *     On failure, edgescope_last_error() returns a thread-local, human-readable
 *     message valid until the next edgescope_* call on the same thread.
 *   - Out-parameters are written only on EDGESCOPE_OK; on failure they are set to
 *     NULL / 0 where applicable.
 *   - Structs carry `struct_size` as the first field; callers MUST set it to
 *     sizeof(struct). The core accepts smaller (older) sizes and zero-fills
 *     the missing tail. Fields are only ever appended.
 *   - Strings returned via `char** out_*` are heap-allocated by the core and
 *     MUST be released with edgescope_string_free().
 *   - Threading: an engine and every session created from it form one
 *     "execution domain". Calls into one domain MUST be serialized by the
 *     caller (frontends use a single serial worker). Different engines may be
 *     used concurrently from different threads. edgescope_now_ns(),
 *     edgescope_api_version(), edgescope_status_str() are thread-safe anywhere.
 *   - Timing: every timestamp in this API (and in exported traces) is
 *     nanoseconds from the same monotonic clock that edgescope_now_ns() reads
 *     (iOS: mach_continuous_time converted to ns, same base as os_signpost;
 *     Android: clock_gettime(CLOCK_BOOTTIME), the Perfetto default). Frontends
 *     MUST use edgescope_now_ns() for spans they report via edgescope_trace_add_span.
 */
#ifndef EDGESCOPE_H_
#define EDGESCOPE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define EDGESCOPE_EXPORT __declspec(dllexport)
#else
#define EDGESCOPE_EXPORT __attribute__((visibility("default")))
#endif

#define EDGESCOPE_API_VERSION 1u

/* ------------------------------------------------------------------------ */
/* Status / errors                                                          */
/* ------------------------------------------------------------------------ */

typedef enum edgescope_status {
  EDGESCOPE_OK = 0,
  EDGESCOPE_E_INVALID_ARG = 1,   /* NULL pointer, bad struct_size, bad dims... */
  EDGESCOPE_E_NOT_FOUND = 2,     /* model dir / graph file / obj_id missing    */
  EDGESCOPE_E_UNSUPPORTED = 3,   /* backend/precision/feature not available    */
  EDGESCOPE_E_BACKEND = 4,       /* error raised by Core ML / QNN / runtime    */
  EDGESCOPE_E_OUT_OF_MEMORY = 5,
  EDGESCOPE_E_BAD_STATE = 6,     /* e.g. predict before set_image              */
  EDGESCOPE_E_IO = 7,            /* file read/write, decode failure            */
  EDGESCOPE_E_INTERNAL = 99
} edgescope_status;

EDGESCOPE_EXPORT uint32_t edgescope_api_version(void);
EDGESCOPE_EXPORT const char* edgescope_status_str(edgescope_status s); /* static str */
EDGESCOPE_EXPORT const char* edgescope_last_error(void);            /* thread-local */
EDGESCOPE_EXPORT void edgescope_string_free(char* s);

/* Build/version info as JSON: {"api_version":1,"git":"...","backends":[...]} */
EDGESCOPE_EXPORT edgescope_status edgescope_build_info_json(char** out_json);

/* Monotonic clock shared by all timing in this library. */
EDGESCOPE_EXPORT int64_t edgescope_now_ns(void);

/* ------------------------------------------------------------------------ */
/* Backends & models (no engine required)                                   */
/* ------------------------------------------------------------------------ */

/*
 * Backend ids (stable strings):
 *   "cpu_ref"  — portable C++ reference (correctness baseline, slow)
 *   "coreml"   — iOS Core ML (compute units via backend_options_json)
 *   "qnn_htp"  — Qualcomm QNN HTP (Hexagon NPU)
 *   "qnn_gpu"  — Qualcomm QNN GPU (Adreno)
 *   "qnn_cpu"  — Qualcomm QNN CPU
 *   "gpu"      — generic GPU framework: picks a GPU provider per device, reports
 *                actual placement and fallbacks (docs/GPU.md). Additive, API v1.
 *   "mock"     — deterministic synthetic outputs, no weights needed (tests/UI)
 * JSON: [{"id":"qnn_htp","available":true,"precisions":["int8","w8a16","fp16"],
 *         "unavailable_reason":null}, ...]
 */
EDGESCOPE_EXPORT edgescope_status edgescope_backends_json(char** out_json);

/* Reads <model_dir>/manifest.json and validates graph files exist.
 * JSON schema: docs/CONTRACT.md §4 "model info". */
EDGESCOPE_EXPORT edgescope_status edgescope_model_inspect_json(const char* model_dir,
                                                      char** out_json);

/* ------------------------------------------------------------------------ */
/* Engine                                                                   */
/* ------------------------------------------------------------------------ */

typedef struct edgescope_engine edgescope_engine;

/* Profiling flags (bitmask). */
enum {
  EDGESCOPE_PROFILE_NONE = 0,
  EDGESCOPE_PROFILE_STAGES = 1u << 0,   /* L1 pipeline stage spans (cheap)      */
  EDGESCOPE_PROFILE_OPS = 1u << 1,      /* L2 per-op timing from the backend    */
  EDGESCOPE_PROFILE_SYSTRACE = 1u << 2, /* L3 os_signpost / ATrace markers      */
  EDGESCOPE_PROFILE_MEMORY = 1u << 3,   /* peak RSS / backend memory per run    */
  EDGESCOPE_PROFILE_SYNC = 1u << 4,     /* force device sync at stage ends so
                                        stage times are exact (default ON
                                        whenever STAGES is set)             */
  EDGESCOPE_PROFILE_PMU = 1u << 5       /* L4 CPU PMU counters (cycles, IPC,
                                        backend stalls, cache/LLC misses)   */
};

typedef struct edgescope_engine_config {
  uint32_t struct_size;
  const char* model_dir;            /* dir containing manifest.json         */
  const char* backend;              /* backend id, see above                */
  const char* precision;            /* "fp32"|"fp16"|"int8"|"w8a16"|NULL=default */
  const char* cache_dir;            /* compiled artifacts (mlmodelc, QNN
                                       context binaries). NULL = no cache   */
  int32_t num_threads;              /* CPU threads, 0 = backend default     */
  uint32_t profile_flags;           /* EDGESCOPE_PROFILE_* bitmask             */
  const char* backend_options_json; /* nullable passthrough, e.g.
                                       {"htp_performance_mode":"burst",
                                        "coreml_compute_units":"cpu_and_ne"} */
} edgescope_engine_config;

/* Loads & compiles all graphs. Recorded as run kind "engine.load". */
EDGESCOPE_EXPORT edgescope_status edgescope_engine_create(const edgescope_engine_config* cfg,
                                                 edgescope_engine** out_engine);
EDGESCOPE_EXPORT void edgescope_engine_destroy(edgescope_engine* engine); /* NULL ok */

/* Engine info JSON: model info + resolved backend/precision + per-graph
 * partition summary (ops on NPU vs fallback). Schema: CONTRACT.md §4. */
EDGESCOPE_EXPORT edgescope_status edgescope_engine_info_json(edgescope_engine* engine,
                                                    char** out_json);

/* May re-initialize backend graphs (e.g. QNN profiling level is fixed at
 * graph init); that cost is recorded as run kind "engine.reinit". */
EDGESCOPE_EXPORT edgescope_status edgescope_engine_set_profile_flags(edgescope_engine* engine,
                                                            uint32_t flags);

/* Runs every graph `iterations` times on synthetic input. Run kind
 * "engine.warmup". */
EDGESCOPE_EXPORT edgescope_status edgescope_engine_warmup(edgescope_engine* engine,
                                                 int32_t iterations);

/* ------------------------------------------------------------------------ */
/* Images, prompts, masks                                                   */
/* ------------------------------------------------------------------------ */

typedef enum edgescope_pixel_format {
  EDGESCOPE_PIXEL_RGBA8888 = 0, /* Android Bitmap ARGB_8888 memory layout */
  EDGESCOPE_PIXEL_BGRA8888 = 1, /* iOS CVPixelBuffer kCVPixelFormatType_32BGRA */
  EDGESCOPE_PIXEL_RGB888 = 2
} edgescope_pixel_format;

/* Upright pixels: the frontend has already applied EXIF/track orientation.
 * The core does NOT retain `data` after the call returns. */
typedef struct edgescope_image {
  uint32_t struct_size;
  int32_t width;
  int32_t height;
  int32_t stride_bytes; /* >= width * bytes_per_pixel */
  int32_t format;       /* edgescope_pixel_format */
  const uint8_t* data;
} edgescope_image;

/* Point label follows SAM convention: 1 = foreground, 0 = background. */
typedef struct edgescope_point {
  float x; /* original-image pixel coordinates (upright) */
  float y;
  int32_t label;
} edgescope_point;

typedef struct edgescope_box {
  float x0, y0, x1, y1; /* original-image pixel coordinates, x0<x1, y0<y1 */
} edgescope_box;

typedef struct edgescope_prompt {
  uint32_t struct_size;
  const edgescope_point* points; /* nullable when num_points == 0 */
  int32_t num_points;
  const edgescope_box* box;      /* nullable */
  int32_t multimask;          /* image mode: 1 -> 3 candidates, 0 -> 1.
                                 video mode: ignored, always 1 per object */
  int32_t use_previous_mask;  /* image mode: feed last low-res logits back
                                 as mask input (iterative refinement)     */
} edgescope_prompt;
/* A prompt must contain >= 1 point or a box, else EDGESCOPE_E_INVALID_ARG. */

typedef struct edgescope_masks edgescope_masks; /* opaque, immutable result */

typedef struct edgescope_mask_view {
  int32_t obj_id;       /* -1 in image mode */
  int32_t width;        /* == source image width  */
  int32_t height;       /* == source image height */
  const uint8_t* data;  /* width*height bytes, row-major, 0 or 255.
                           Valid until edgescope_masks_release().        */
  float iou_score;      /* predicted IoU */
  float object_score;   /* video: object-presence logit; image: 0 */
  int32_t present;      /* video: 0 if object judged absent/occluded */
} edgescope_mask_view;

EDGESCOPE_EXPORT int32_t edgescope_masks_count(const edgescope_masks* masks);
EDGESCOPE_EXPORT int64_t edgescope_masks_frame_index(const edgescope_masks* masks); /* -1 image */
EDGESCOPE_EXPORT int64_t edgescope_masks_run_id(const edgescope_masks* masks);
EDGESCOPE_EXPORT edgescope_status edgescope_masks_get(const edgescope_masks* masks,
                                             int32_t index,
                                             edgescope_mask_view* out_view);
EDGESCOPE_EXPORT void edgescope_masks_release(edgescope_masks* masks); /* NULL ok */

/* ------------------------------------------------------------------------ */
/* Image session: encode once, prompt many times                            */
/* ------------------------------------------------------------------------ */

typedef struct edgescope_image_session edgescope_image_session;

EDGESCOPE_EXPORT edgescope_status edgescope_image_session_create(edgescope_engine* engine,
                                                        edgescope_image_session** out);
EDGESCOPE_EXPORT void edgescope_image_session_destroy(edgescope_image_session* s);

/* Preprocess + image encoder; caches embeddings. Run kind "image.set". */
EDGESCOPE_EXPORT edgescope_status edgescope_image_set(edgescope_image_session* s,
                                             const edgescope_image* image);

/* Prompt encoder + mask decoder + postprocess. Run kind "image.predict".
 * Masks sorted by iou_score descending. */
EDGESCOPE_EXPORT edgescope_status edgescope_image_predict(edgescope_image_session* s,
                                                 const edgescope_prompt* prompt,
                                                 edgescope_masks** out_masks);

/* ------------------------------------------------------------------------ */
/* Video session: streaming, forward-only tracking with SAM2 memory         */
/* ------------------------------------------------------------------------ */

typedef struct edgescope_video_session edgescope_video_session;

typedef struct edgescope_video_config {
  uint32_t struct_size;
  int32_t max_objects;        /* 0 -> default 8  */
  int32_t num_memory_frames;  /* 0 -> model default (7, as in SAM2) */
  int32_t max_obj_pointers;   /* 0 -> model default (16) */
} edgescope_video_config;

EDGESCOPE_EXPORT edgescope_status edgescope_video_session_create(edgescope_engine* engine,
                                                        const edgescope_video_config* cfg,
                                                        edgescope_video_session** out);
EDGESCOPE_EXPORT void edgescope_video_session_destroy(edgescope_video_session* s);

/* Push the next frame (frame_index assigned 0,1,2,...). Encodes it and
 * propagates every tracked object (memory attention -> mask decoder ->
 * memory encoder). Returns one mask per tracked object (count may be 0).
 * All frames in a session must share dimensions until reset.
 * Run kind "video.frame". */
EDGESCOPE_EXPORT edgescope_status edgescope_video_push_frame(edgescope_video_session* s,
                                                    const edgescope_image* frame,
                                                    edgescope_masks** out_masks);

/* Add/refine object `obj_id` (>= 0) on the CURRENT (last pushed) frame;
 * that frame becomes a conditioning frame for the object. Returns masks for
 * ALL objects on the current frame. EDGESCOPE_E_BAD_STATE if no frame pushed.
 * Run kind "video.prompt". */
EDGESCOPE_EXPORT edgescope_status edgescope_video_add_prompt(edgescope_video_session* s,
                                                    int32_t obj_id,
                                                    const edgescope_prompt* prompt,
                                                    edgescope_masks** out_masks);

EDGESCOPE_EXPORT edgescope_status edgescope_video_remove_object(edgescope_video_session* s,
                                                       int32_t obj_id);
/* Drops all objects, memory and frame state; next push is frame 0. */
EDGESCOPE_EXPORT edgescope_status edgescope_video_reset(edgescope_video_session* s);

/* ------------------------------------------------------------------------ */
/* Profiling / tracing                                                      */
/* ------------------------------------------------------------------------ */

/* Merge key/values into trace + benchmark metadata (device model, SoC, OS,
 * thermal state, app version...). `json` must be a JSON object. */
EDGESCOPE_EXPORT edgescope_status edgescope_trace_set_metadata(edgescope_engine* engine,
                                                      const char* json);

/* Record a frontend-measured span (e.g. "app.decode", "app.render") using
 * edgescope_now_ns() timestamps. run_id = id of the run it belongs to, or -1. */
EDGESCOPE_EXPORT edgescope_status edgescope_trace_add_span(edgescope_engine* engine,
                                                  const char* name,
                                                  int64_t start_ns,
                                                  int64_t end_ns,
                                                  int64_t run_id);

/* Summary of the most recent run (any kind). Schema: CONTRACT.md §5.2. */
EDGESCOPE_EXPORT edgescope_status edgescope_trace_last_run_json(edgescope_engine* engine,
                                                       char** out_json);

typedef enum edgescope_trace_format {
  EDGESCOPE_TRACE_CHROME_JSON = 0,   /* Chrome Trace Event / Perfetto loadable */
  EDGESCOPE_TRACE_SUMMARY_JSON = 1,  /* per-stage, per-app & per-op statistics */
  EDGESCOPE_TRACE_PERF_LOG_JSON = 2, /* structured run-by-run + summary JSON   */
  EDGESCOPE_TRACE_PERF_LOG_DIR = 3   /* directory bundle (JSON + JSONL + CSV)  */
} edgescope_trace_format;

/* Export everything buffered since the last clear to `path` (a file for formats
 * 0..2, or a directory created/updated in place for EDGESCOPE_TRACE_PERF_LOG_DIR).
 * Full schema and bundle layout: docs/PERF_LOG.md. */
EDGESCOPE_EXPORT edgescope_status edgescope_trace_export(edgescope_engine* engine,
                                                int32_t format,
                                                const char* path);
EDGESCOPE_EXPORT edgescope_status edgescope_trace_clear(edgescope_engine* engine);

/* ------------------------------------------------------------------------ */
/* Headless benchmark                                                       */
/* ------------------------------------------------------------------------ */

/* Runs a scripted scenario (config schema: CONTRACT.md §6) with warmup and
 * N iterations, decoding inputs itself. Writes the report JSON (and the
 * Chrome trace if config.trace_path set) and returns the report string. */
EDGESCOPE_EXPORT edgescope_status edgescope_benchmark_run(edgescope_engine* engine,
                                                 const char* config_json,
                                                 char** out_report_json);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* EDGESCOPE_H_ */
