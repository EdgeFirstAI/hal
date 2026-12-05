#ifndef EDGEFIRST_DECODER_H
#define EDGEFIRST_DECODER_H

/**
 * @file decoder.h
 * @brief EdgeFirst model output decoding C API
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Au-Zone Technologies. All Rights Reserved.
 *
 * Turns raw model output tensors into detections and segmentation masks.
 *
 * Configuration is a builder: set fields on an `ef_decoder_params`, then build
 * a decoder from it. Exactly one configuration source must be supplied: an
 * output list, JSON, YAML, or a file.
 *
 * Detections come back as `ef_detect_box_list`. The box / mask / tile
 * layouts themselves live in header-only `edgefirst/detect.h`.
 */

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "edgefirst/detect.h"
#include "edgefirst/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief An opaque decoder.
 */
typedef struct ef_decoder ef_decoder;

/** @brief Opaque decoder configuration, built up field by field. */
typedef struct ef_decoder_params ef_decoder_params;

/** @brief An opaque list of segmentation masks. */
typedef struct ef_segmentation_list ef_segmentation_list;

/** @brief Prototype tensors from `ef_decoder_decode_proto`. */
typedef struct ef_proto_data ef_proto_data;

/** @brief Decoder-local ByteTrack handle. */
typedef struct ef_decoder_tracker ef_decoder_tracker;

/** @brief Track list from `ef_decoder_decode_tracked`. */
typedef struct ef_decoder_track_list ef_decoder_track_list;

/**
 * @name EF_INFER_DTYPE_*
 * @brief Model I/O dtype names for `ef_infer_signals_add_input`/
 * `ef_infer_signals_add_output`.
 *
 * Aliases of `edgefirst/tensor.h`'s `EF_DTYPE_*`. `EF_DTYPE_U64` and
 * `EF_DTYPE_F64` are refused with `EINVAL`.
 */
#define EF_INFER_DTYPE_INT8 EF_DTYPE_I8
#define EF_INFER_DTYPE_UINT8 EF_DTYPE_U8
#define EF_INFER_DTYPE_INT16 EF_DTYPE_I16
#define EF_INFER_DTYPE_UINT16 EF_DTYPE_U16
#define EF_INFER_DTYPE_INT32 EF_DTYPE_I32
#define EF_INFER_DTYPE_UINT32 EF_DTYPE_U32
#define EF_INFER_DTYPE_FLOAT16 EF_DTYPE_F16
#define EF_INFER_DTYPE_FLOAT32 EF_DTYPE_F32
#define EF_INFER_DTYPE_INT64 EF_DTYPE_I64


/* Generated with cbindgen:0.29.4 */

/* WARNING: The generated portion of this file is produced by cbindgen. Do not modify it directly. */

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>



/**
 * NMS mode, for `ef_decoder_params_set_nms`.
 */
enum ef_nms
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * No NMS (end-to-end models with NMS in the graph).
   */
  EF_NMS_OFF = 0,
  /**
   * The model config's mode, else class-aware.
   */
  EF_NMS_AUTO = 1,
  /**
   * Suppress only boxes that share a class label.
   */
  EF_NMS_CLASS_AWARE = 2,
  /**
   * Suppress overlapping boxes regardless of class label.
   */
  EF_NMS_CLASS_AGNOSTIC = 3,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_nms ef_nms;
#else
typedef uint32_t ef_nms;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * Post-processing family, for `ef_decoder_params_add_output`.
 */
enum ef_decoder_type
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  EF_DECODER_TYPE_ULTRALYTICS = 0,
  EF_DECODER_TYPE_MODEL_PACK = 1,
  /**
   * Generic semantic segmentation, decoded by `ef_decoder_decode_semantic`.
   */
  EF_DECODER_TYPE_SEMANTIC = 2,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_decoder_type ef_decoder_type;
#else
typedef uint32_t ef_decoder_type;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * Semantic segmentation decode mode, for `ef_semantic_options_set_mode`.
 */
enum ef_decode_mode
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * Upsample the scores of every class, then take the argmax.
   */
  EF_DECODE_MODE_ACCURATE = 0,
  /**
   * Argmax at the model's output resolution, then nearest upsampling.
   */
  EF_DECODE_MODE_FAST = 1,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_decode_mode ef_decode_mode;
#else
typedef uint32_t ef_decode_mode;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * Ultralytics architecture, for `ef_decoder_params_set_decoder_version`.
 */
enum ef_decoder_version
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  EF_DECODER_VERSION_YOLOV5 = 0,
  EF_DECODER_VERSION_YOLOV8 = 1,
  EF_DECODER_VERSION_YOLO11 = 2,
  /**
   * End-to-end, with NMS in the model.
   */
  EF_DECODER_VERSION_YOLO26 = 3,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_decoder_version ef_decoder_version;
#else
typedef uint32_t ef_decoder_version;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * Kind of a model output, for `ef_decoder_params_add_output`.
 */
enum ef_output_type
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  EF_OUTPUT_TYPE_DETECTION = 0,
  EF_OUTPUT_TYPE_BOXES = 1,
  EF_OUTPUT_TYPE_SCORES = 2,
  EF_OUTPUT_TYPE_PROTOS = 3,
  EF_OUTPUT_TYPE_SEGMENTATION = 4,
  EF_OUTPUT_TYPE_MASK_COEFFICIENTS = 5,
  EF_OUTPUT_TYPE_MASK = 6,
  EF_OUTPUT_TYPE_CLASSES = 7,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_output_type ef_output_type;
#else
typedef uint32_t ef_output_type;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * A named tensor axis, for the `dims` of `ef_decoder_params_add_output`.
 */
enum ef_dim_name
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  EF_DIM_NAME_BATCH = 0,
  EF_DIM_NAME_HEIGHT = 1,
  EF_DIM_NAME_WIDTH = 2,
  EF_DIM_NAME_NUM_CLASSES = 3,
  EF_DIM_NAME_NUM_FEATURES = 4,
  EF_DIM_NAME_NUM_BOXES = 5,
  EF_DIM_NAME_NUM_PROTOS = 6,
  EF_DIM_NAME_NUM_ANCHORS_X_FEATURES = 7,
  EF_DIM_NAME_PADDING = 8,
  EF_DIM_NAME_BOX_COORDS = 9,
  /**
   * An axis the decoder does not interpret. It never satisfies a
   * required dimension.
   */
  EF_DIM_NAME_UNKNOWN = 10,
  /**
   * Query axis of mask-classification outputs.
   */
  EF_DIM_NAME_NUM_QUERIES = 11,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_dim_name ef_dim_name;
#else
typedef uint32_t ef_dim_name;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * Overlap metric, for `ef_merge_config.metric`.
 */
enum ef_match_metric
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * Intersection-over-Union.
   */
  EF_MATCH_METRIC_IOU = 0,
  /**
   * Intersection-over-Smaller (default).
   */
  EF_MATCH_METRIC_IOS = 1,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_match_metric ef_match_metric;
#else
typedef uint32_t ef_match_metric;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * What a tiled merge emits per matched group, for `ef_merge_config.mode`.
 */
enum ef_merge_mode
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * Keep the highest-scoring box (default).
   */
  EF_MERGE_MODE_KEEP_BEST = 0,
  /**
   * Replace the group with its enclosing union.
   */
  EF_MERGE_MODE_UNION = 1,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_merge_mode ef_merge_mode;
#else
typedef uint32_t ef_merge_mode;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * Container format the model was read from, for `ef_infer_signals_new`.
 */
enum ef_model_source
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  EF_MODEL_SOURCE_ONNX = 0,
  EF_MODEL_SOURCE_TF_LITE = 1,
  /**
   * Accepted, but inference refuses it.
   */
  EF_MODEL_SOURCE_OTHER = 2,
  EF_MODEL_SOURCE_CORE_ML = 3,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_model_source ef_model_source;
#else
typedef uint32_t ef_model_source;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * The source of a resolved model configuration value, from
 * `ef_model_config_source`.
 */
enum ef_config_source
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * `edgefirst.json` embedded in the model file.
   */
  EF_CONFIG_SOURCE_EMBEDDED_EDGEFIRST = 0,
  /**
   * `edgefirst.json` (and `labels.txt`) beside the model file.
   */
  EF_CONFIG_SOURCE_SIDECAR_EDGEFIRST = 1,
  /**
   * Hugging Face configs embedded in the model file.
   */
  EF_CONFIG_SOURCE_EMBEDDED_HF = 2,
  /**
   * Hugging Face configs beside the model file.
   */
  EF_CONFIG_SOURCE_SIDECAR_HF = 3,
  /**
   * Ultralytics export metadata.
   */
  EF_CONFIG_SOURCE_ULTRALYTICS_METADATA = 4,
  /**
   * Guessed from the model's input and output names and shapes.
   */
  EF_CONFIG_SOURCE_HEURISTIC = 5,
  /**
   * The documented default.
   */
  EF_CONFIG_SOURCE_DEFAULT = 6,
  /**
   * A caller override (`ef_model_overrides_set`).
   */
  EF_CONFIG_SOURCE_OVERRIDE = 7,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_config_source ef_config_source;
#else
typedef uint32_t ef_config_source;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * The family a model configuration identifies, from
 * `ef_model_config_family`.
 */
enum ef_model_family
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * Described by an `edgefirst.json`.
   */
  EF_MODEL_FAMILY_EDGE_FIRST = 0,
  /**
   * An Ultralytics export.
   */
  EF_MODEL_FAMILY_ULTRALYTICS = 1,
  /**
   * A Hugging Face export.
   */
  EF_MODEL_FAMILY_HUGGING_FACE = 2,
  /**
   * Configured only by overrides.
   */
  EF_MODEL_FAMILY_UNKNOWN = 3,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_model_family ef_model_family;
#else
typedef uint32_t ef_model_family;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * What a model's outputs decode to, from `ef_model_config_task`.
 */
enum ef_model_task
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * Bounding boxes.
   */
  EF_MODEL_TASK_DETECT = 0,
  /**
   * Bounding boxes with instance masks.
   */
  EF_MODEL_TASK_SEGMENT = 1,
  /**
   * A per-pixel class map.
   */
  EF_MODEL_TASK_SEMANTIC = 2,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_model_task ef_model_task;
#else
typedef uint32_t ef_model_task;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * A resolved value whose source is recorded, for `ef_model_config_source`.
 */
enum ef_config_field
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * Input normalization.
   */
  EF_CONFIG_FIELD_NORMALIZATION = 0,
  /**
   * Resize mode.
   */
  EF_CONFIG_FIELD_RESIZE = 1,
  /**
   * Letterbox placement.
   */
  EF_CONFIG_FIELD_PLACEMENT = 2,
  /**
   * Letterbox pad value and its space.
   */
  EF_CONFIG_FIELD_PAD = 3,
  /**
   * Resampling filter.
   */
  EF_CONFIG_FIELD_INTERPOLATION = 4,
  /**
   * Model task.
   */
  EF_CONFIG_FIELD_TASK = 5,
  /**
   * Semantic decode mode.
   */
  EF_CONFIG_FIELD_DECODE_MODE = 6,
  /**
   * Class labels.
   */
  EF_CONFIG_FIELD_LABELS = 7,
  /**
   * Model input size.
   */
  EF_CONFIG_FIELD_SIZE = 8,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_config_field ef_config_field;
#else
typedef uint32_t ef_config_field;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * An owned list of detections.
 */
typedef struct ef_detect_box_list ef_detect_box_list;

/**
 * Raw model I/O signals, accumulated field by field.
 */
typedef struct ef_infer_signals ef_infer_signals;

/**
 * An inferred Ultralytics schema. Its JSON views are rendered on demand by
 * [`ef_inferred_schema_json`]/[`ef_inferred_schema_labels_json`].
 */
typedef struct ef_inferred_schema ef_inferred_schema;

/**
 * A resolved model configuration. Free with [`ef_model_config_free`].
 */
typedef struct ef_model_config ef_model_config;

/**
 * Overrides applied after every discovered source. Build with
 * [`ef_model_overrides_new`], free with [`ef_model_overrides_free`].
 */
typedef struct ef_model_overrides ef_model_overrides;

/**
 * Runtime options of a semantic decode. Build with
 * [`ef_semantic_options_new`], free with [`ef_semantic_options_free`].
 */
typedef struct ef_semantic_options ef_semantic_options;

/**
 * Accumulates detections from every tile of one frame.
 */
typedef struct ef_tiled_frame_accumulator ef_tiled_frame_accumulator;

/**
 * One track written by [`ef_decoder_decode_tracked`].
 */
typedef struct ef_decoder_track {
  uint8_t uuid[16];
  float xmin;
  float ymin;
  float xmax;
  float ymax;
  int32_t count;
  uint64_t created;
  uint64_t last_updated;
} ef_decoder_track;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * ABI version of this library's C surface.
 *
 * @return the version; this call cannot fail.
 */
uint32_t ef_decoder_abi_version(void);

/**
 * Create an empty detection list.
 *
 * @return the list, or `NULL` with `errno` set.
 */
struct ef_detect_box_list *ef_detect_box_list_new(void);

/**
 * Append a detection.
 *
 * @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL` list
 *         or box; `ENOMEM` when the list cannot grow.
 *
 * # Safety
 * `l` and `b` must be `NULL` or valid.
 */
int ef_detect_box_list_push(struct ef_detect_box_list *l, const ef_detect_box *b);

/**
 * Create decoder parameters with the library's defaults.
 *
 * @return the parameters, or `NULL` with `errno` set.
 */
ef_decoder_params *ef_decoder_params_new(void);

/**
 * Free decoder parameters. Freeing `NULL` is a no-op.
 *
 * # Safety
 * `p` must be `NULL` or have come from this library.
 */
void ef_decoder_params_free(ef_decoder_params *p);

/**
 * Minimum confidence for a detection to be kept.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle.
 *
 * # Safety
 * `p` must be `NULL` or a live parameter set.
 */
int ef_decoder_params_set_score_threshold(ef_decoder_params *p, float v);

/**
 * IoU above which NMS suppresses the lower-scoring box.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle.
 *
 * # Safety
 * `p` must be `NULL` or a live parameter set.
 */
int ef_decoder_params_set_iou_threshold(ef_decoder_params *p, float v);

/**
 * How many candidates survive into NMS, ranked by score; 0 is unbounded.
 *
 * Unset, the cap is 300, or 30 000 when multi-label decode is on, from
 * `ef_decoder_params_set_multi_label` or the model config's
 * `nms_multi_label`.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle.
 *
 * # Safety
 * `p` must be `NULL` or a live parameter set.
 */
int ef_decoder_params_set_pre_nms_top_k(ef_decoder_params *p, size_t v);

/**
 * Maximum detections returned per frame, on every decode path. Default 300.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle.
 *
 * # Safety
 * `p` must be `NULL` or a live parameter set.
 */
int ef_decoder_params_set_max_det(ef_decoder_params *p, size_t v);

/**
 * Set the model's input dimensions, when the config does not carry them.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle or a
 *         zero dimension.
 *
 * # Safety
 * `p` must be `NULL` or a live parameter set.
 */
int ef_decoder_params_set_input_dims(ef_decoder_params *p, size_t width, size_t height);

/**
 * NMS mode, an `EF_NMS_*` code: `EF_NMS_OFF`, `EF_NMS_AUTO` (the model
 * config's mode, else class-aware), `EF_NMS_CLASS_AWARE` or
 * `EF_NMS_CLASS_AGNOSTIC`.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle or
 *         any other value.
 *
 * # Safety
 * `p` must be `NULL` or a live parameter set.
 */
int ef_decoder_params_set_nms(ef_decoder_params *p, uint32_t nms);

/**
 * Multi-label decode: 1 emits one box per class above the score threshold,
 * 0 one per anchor. Overrides the model config's `nms_multi_label`; unset,
 * the config decides, else off. The candidates go through the NMS mode
 * unchanged: class-aware keeps every class of an anchor, class-agnostic
 * suppresses across them. Tracked decode always uses one label per box.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle or
 *         any other value.
 *
 * # Safety
 * `p` must be `NULL` or a live parameter set.
 */
int ef_decoder_params_set_multi_label(ef_decoder_params *p, int32_t enabled);

/**
 * Configure from a JSON string. `len` may be 0 for NUL-terminated.
 *
 * @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
 *         handle or string, or a non-UTF-8 string; `ENOMEM` when the string
 *         cannot be copied.
 *
 * # Safety
 * `json` must be readable for `len` bytes, or NUL-terminated.
 */
int ef_decoder_params_set_config_json(ef_decoder_params *p, const char *json, size_t len);

/**
 * Configure from a YAML string. `len` may be 0 for NUL-terminated.
 *
 * @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
 *         handle or string, or a non-UTF-8 string; `ENOMEM` when the string
 *         cannot be copied.
 *
 * # Safety
 * `yaml` must be readable for `len` bytes, or NUL-terminated.
 */
int ef_decoder_params_set_config_yaml(ef_decoder_params *p, const char *yaml, size_t len);

/**
 * Configure from a file, JSON or YAML detected by extension and content.
 *
 * @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
 *         handle or path, or a non-UTF-8 path; `ENOMEM` when the path cannot
 *         be copied. The file is read by `ef_decoder_new`.
 *
 * # Safety
 * `path` must be a NUL-terminated string.
 */
int ef_decoder_params_set_config_file(ef_decoder_params *p, const char *path);

/**
 * Build a decoder.
 *
 * Exactly one configuration source must be set: JSON, YAML, a file, or
 * outputs added with `ef_decoder_params_add_output`. Supplying none or more
 * than one is an error.
 *
 * The parameters are not consumed and may be reused.
 *
 * @return the decoder, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 *         handle, no configuration source or more than one, or a
 *         configuration the decoder rejects; the `errno` of a failed read of
 *         a configuration file; `ENOMEM` when an allocation fails.
 *
 * # Safety
 * `p` must be a live parameter set.
 */
ef_decoder *ef_decoder_new(const ef_decoder_params *p);

/**
 * Free a decoder. Freeing `NULL` is a no-op.
 *
 * # Safety
 * `d` must be `NULL` or have come from this library.
 */
void ef_decoder_free(ef_decoder *d);

/**
 * The model's input dimensions, when known.
 *
 * @return 0 on success, or -1 with `errno` set: `ENODATA` when the
 *         configuration did not declare them; `EINVAL` for a `NULL`
 *         argument.
 *
 * # Safety
 * `width` and `height` must be writable.
 */
int ef_decoder_input_dims(const ef_decoder *d, size_t *width, size_t *height);

/**
 * Whether the model emits normalized box coordinates.
 *
 * @return 1 yes, 0 no, or -1 with `errno` set: `ENODATA` when the
 *         configuration does not say; `EINVAL` for a `NULL` `d`.
 *
 * # Safety
 * `d` must be `NULL` or live.
 */
int ef_decoder_normalized_boxes(const ef_decoder *d);

/**
 * Whether `ef_decoder_decode` emits one box per class above the score
 * threshold instead of one per anchor. Tracked decode always uses one label
 * per box.
 *
 * @return 1 yes, 0 no, or -1 with `errno` `EINVAL` when `d` is `NULL`.
 *
 * # Safety
 * `d` must be `NULL` or live.
 */
int ef_decoder_multi_label(const ef_decoder *d);

/**
 * The model type as a NUL-terminated string the caller must free with
 * [`ef_decoder_string_free`].
 *
 * @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 *         `d`; `ENOMEM` when it cannot be allocated.
 *
 * # Safety
 * `d` must be `NULL` or live.
 */
char *ef_decoder_model_type(const ef_decoder *d);

/**
 * Free a string this library returned. Freeing `NULL` is a no-op.
 *
 * Every `char *` this library returns is freed with this function, never
 * with `free(3)`.
 *
 * # Safety
 * `s` must be `NULL` or have come from this library.
 */
void ef_decoder_string_free(char *s);

/**
 * Decode model outputs into detections and, for segmentation models, masks.
 *
 * `out_masks` may be `NULL` when masks are not wanted.
 *
 * @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
 *         argument or zero `count`; `EACCES` when an output is not declared
 *         CPU-readable; `ENOMEM` when an allocation fails; otherwise
 *         `EBADMSG`. Both out-parameters are written only on success.
 *
 * # Safety
 * `outputs` must point to `count` live tensor handles.
 */
int ef_decoder_decode(const ef_decoder *d,
                      const ef_tensor *const *outputs,
                      size_t count,
                      struct ef_detect_box_list **out_boxes,
                      ef_segmentation_list **out_masks);

/**
 * Number of detections.
 *
 * @return the count, or 0 with `errno` `EINVAL` for a `NULL` list. Set
 *         `errno` to 0 before the call to tell an empty list from a failure.
 *
 * # Safety
 * `l` must be `NULL` or valid.
 */
size_t ef_detect_box_list_len(const struct ef_detect_box_list *l);

/**
 * Copy detection `index` into `out`.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a null argument or
 *         out-of-range index.
 *
 * # Safety
 * `out` must be writable.
 */
int ef_detect_box_list_get(const struct ef_detect_box_list *l, size_t index, ef_detect_box *out);

/**
 * Borrow the detections as a C array, for `ef_bytetrack_update`. An empty
 * list returns a non-`NULL` pointer that must not be dereferenced.
 *
 * @return the first element, or `NULL` with `errno` set: `EINVAL` for a
 *         `NULL` list, `EIO` on an internal error. Pair with
 *         [`ef_detect_box_list_len`].
 *
 * # Safety
 * `l` must be `NULL` or valid.
 */
const ef_detect_box *ef_detect_box_list_data(const struct ef_detect_box_list *l);

/**
 * Free a detection list. Freeing `NULL` is a no-op.
 *
 * Frees an `ef_detect_box_list *` returned by any EdgeFirst entry point.
 *
 * # Safety
 * `l` must be `NULL` or have come from this library.
 */
void ef_detect_box_list_free(struct ef_detect_box_list *l);

/**
 * Number of masks.
 *
 * @return the count, or 0 with `errno` `EINVAL` for a `NULL` list. Set
 *         `errno` to 0 before the call to tell an empty list from a failure.
 *
 * # Safety
 * `l` must be `NULL` or valid.
 */
size_t ef_segmentation_list_len(const ef_segmentation_list *l);

/**
 * The mask region for entry `index`, in normalized coordinates.
 *
 * The region is snapped to the proto grid and encloses the companion
 * detection's box.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a null argument or
 *         bad index.
 *
 * # Safety
 * All out-parameters must be writable.
 */
int ef_segmentation_list_get_bbox(const ef_segmentation_list *l,
                                  size_t index,
                                  float *xmin,
                                  float *ymin,
                                  float *xmax,
                                  float *ymax);

/**
 * Borrow the masks as a C array.
 *
 * The views are materialised on the first call and cached; every returned
 * pointer stays valid for the list's life. An empty list returns a
 * non-`NULL` pointer that must not be dereferenced.
 *
 * @return the first element, or `NULL` with `errno` set: `EINVAL` for a
 *         `NULL` list; `EACCES` when a mask is not declared CPU-readable;
 *         `ENOMEM` when the views cannot be allocated; `EIO` on an internal
 *         error. Pair with [`ef_segmentation_list_len`].
 *
 * # Safety
 * `l` must be `NULL` or valid, and must outlive any use of the result.
 */
const ef_segmentation *ef_segmentation_list_data(ef_segmentation_list *l);

/**
 * Append a programmatic output spec.
 *
 * `type_`: an `EF_OUTPUT_TYPE_*` code.
 * `decoder`: an `EF_DECODER_TYPE_*` code.
 * `dims`, when not NULL, holds `ndim` `EF_DIM_NAME_*` codes.
 *
 * @return the new output's index, or -1 with `errno` set: `EINVAL` for a
 *         `NULL` handle or `shape`, a zero `ndim`, or an unknown `type_`,
 *         `decoder` or `dims` code; `ENOMEM` when an allocation fails.
 *
 * # Safety
 * `shape` must point to `ndim` sizes; `dims` may be NULL.
 */
int ef_decoder_params_add_output(ef_decoder_params *p,
                                 uint32_t type,
                                 uint32_t decoder,
                                 const size_t *shape,
                                 const uint32_t *dims,
                                 size_t ndim);

/**
 * Set quantization on output `index`.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle or
 *         an `index` that names no output.
 *
 * # Safety
 * `p` must be `NULL` or a live handle from this library.
 */
int ef_decoder_params_output_set_quantization(ef_decoder_params *p,
                                              int index,
                                              float scale,
                                              int zero_point);

/**
 * Set anchors on a detection output. `anchors` is `num_anchors` pairs.
 *
 * @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
 *         handle or `anchors`, an `index` that names no output, or an output
 *         that is not a detection; `ENOMEM` when the anchors cannot be
 *         copied.
 *
 * # Safety
 * `p` must be live; `anchors` must point to `num_anchors` pairs.
 */
int ef_decoder_params_output_set_anchors(ef_decoder_params *p,
                                         int index,
                                         const float (*anchors)[2],
                                         size_t num_anchors);

/**
 * Mark a detection/boxes output as normalized (`1`) or pixel (`0`).
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle, an
 *         `index` that names no output, or an output that is neither a
 *         detection nor boxes.
 *
 * # Safety
 * `p` must be `NULL` or a live handle from this library.
 */
int ef_decoder_params_output_set_normalized(ef_decoder_params *p, int index, int normalized);

/**
 * Decoder version, an `EF_DECODER_VERSION_*` code.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle or
 *         any other value.
 *
 * # Safety
 * `p` must be `NULL` or a live handle from this library.
 */
int ef_decoder_params_set_decoder_version(ef_decoder_params *p, uint32_t version);

/**
 * Decode detections and, for segmentation models, proto tensors.
 *
 * @return the proto data, or `NULL`. `NULL` with `errno` set on failure:
 *         `EINVAL` for a `NULL` argument or zero `count`; `EACCES` when an
 *         output is not declared CPU-readable; `ENOMEM` when an allocation
 *         fails; otherwise `EBADMSG`. `NULL` without an error when the
 *         model has no prototypes, in which case `*out_boxes` is still
 *         written: set `errno` to 0 before the call to tell the two apart.
 *         `*out_boxes` is written only on success.
 *
 * # Safety
 * `outputs` must point to `count` live handles.
 */
ef_proto_data *ef_decoder_decode_proto(const ef_decoder *d,
                                       const ef_tensor *const *outputs,
                                       size_t count,
                                       struct ef_detect_box_list **out_boxes);

/**
 * Free proto data. NULL is a no-op.
 *
 * # Safety
 * `proto` must be `NULL` or have come from this library.
 */
void ef_proto_data_free(ef_proto_data *proto);

/**
 * Proto layout: 0 NHWC, 1 NCHW.
 *
 * @return the layout, or -1 with `errno` `EINVAL` for a `NULL` handle.
 *
 * # Safety
 * `proto` must be `NULL` or a live handle from this library.
 */
int32_t ef_proto_data_layout(const ef_proto_data *proto);

/**
 * Take ownership of the proto tensor.
 *
 * @return the tensor, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 *         handle; `ENOENT` when it was already taken.
 *
 * # Safety
 * `proto` must be `NULL` or a live handle from this library.
 */
ef_tensor *ef_proto_data_take_protos(ef_proto_data *proto);

/**
 * Take ownership of the mask-coefficient tensor.
 *
 * @return the tensor, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 *         handle; `ENOENT` when it was already taken.
 *
 * # Safety
 * `proto` must be `NULL` or a live handle from this library.
 */
ef_tensor *ef_proto_data_take_mask_coefficients(ef_proto_data *proto);

/**
 * Dequantize an integer tensor into a pre-allocated f32 tensor.
 *
 * @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
 *         argument, a non-f32 `output`, an unsupported `input` dtype or
 *         mismatched element counts; `EACCES` when `input` is not declared
 *         CPU-readable or `output` not CPU-writable; `ENOMEM` when an
 *         allocation fails; otherwise `EIO`.
 *
 * # Safety
 * `input` and `output` must be live handles.
 */
int ef_dequantize(const ef_tensor *input, float scale, int zero_point, ef_tensor *output);

/**
 * Convert segmentation `index` to a new `[H, W]` u8 tensor.
 *
 * @return the tensor, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 *         list or an out-of-range `index`; `EBADMSG` for a malformed mask;
 *         `EACCES` when the mask is not declared CPU-readable; `ENOMEM` when
 *         an allocation fails; otherwise `EIO`.
 *
 * # Safety
 * `list` must be a live handle from this library.
 */
ef_tensor *ef_segmentation_to_mask(const ef_segmentation_list *list, size_t index);

/**
 * Create a decoder-local tracker.
 *
 * @return the tracker, or `NULL` with `errno` set.
 */
ef_decoder_tracker *ef_decoder_tracker_new(void);

/**
 * Free a decoder-local tracker. NULL is a no-op.
 *
 * # Safety
 * `t` must be `NULL` or have come from [`ef_decoder_tracker_new`].
 */
void ef_decoder_tracker_free(ef_decoder_tracker *t);

/**
 * Number of tracks.
 *
 * @return the count, or 0 with `errno` `EINVAL` for a `NULL` list. Set
 *         `errno` to 0 before the call to tell an empty list from a failure.
 *
 * # Safety
 * `l` must be `NULL` or a live handle from this library.
 */
size_t ef_decoder_track_list_len(const ef_decoder_track_list *l);

/**
 * Copy track `index` into `out`.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a null argument or
 *         out-of-range index.
 *
 * # Safety
 * `l` and `out` must be live or NULL as documented.
 */
int ef_decoder_track_list_get(const ef_decoder_track_list *l,
                              size_t index,
                              struct ef_decoder_track *out);

/**
 * Free a decoder track list. NULL is a no-op.
 *
 * # Safety
 * `l` must be `NULL` or have come from this library.
 */
void ef_decoder_track_list_free(ef_decoder_track_list *l);

/**
 * Decode and update a decoder-owned tracker.
 *
 * `out_masks` and `out_tracks` may be `NULL` when not wanted.
 *
 * @return 0 on success, or -1 with `errno` set, as [`ef_decoder_decode`]
 *         does: `EINVAL` for a `NULL` argument or zero `count`; `EACCES`
 *         when an output is not declared CPU-readable; `ENOMEM` when an
 *         allocation fails; otherwise `EBADMSG`. The out-parameters are
 *         written only on success.
 *
 * The tracker may have consumed the frame when the call fails: an error
 * raised after the tracker update, including `ENOMEM` while the results are
 * copied out, leaves the tracker advanced by this frame. Resubmitting that
 * frame to the same tracker advances it a second time.
 *
 * # Safety
 * `outputs` must point to `count` live handles.
 */
int ef_decoder_decode_tracked(const ef_decoder *d,
                              ef_decoder_tracker *tracker,
                              uint64_t timestamp,
                              const ef_tensor *const *outputs,
                              size_t count,
                              struct ef_detect_box_list **out_boxes,
                              ef_segmentation_list **out_masks,
                              ef_decoder_track_list **out_tracks);

/**
 * Free a mask list. Freeing `NULL` is a no-op.
 *
 * # Safety
 * `l` must be `NULL` or have come from this library.
 */
void ef_segmentation_list_free(ef_segmentation_list *l);

/**
 * Create empty signals for a model read from `source`, an
 * `EF_MODEL_SOURCE_*` code.
 *
 * @return the signals, or `NULL` with `errno` set: `EINVAL` for an
 *         unrecognized source; `ENOMEM` when an allocation fails.
 */
struct ef_infer_signals *ef_infer_signals_new(uint32_t source);

/**
 * Free signals. Freeing `NULL` is a no-op.
 *
 * # Safety
 * `s` must be `NULL` or have come from this library.
 */
void ef_infer_signals_free(struct ef_infer_signals *s);

/**
 * Append an input tensor. `dtype` is an `EF_DTYPE_*` code from
 * `edgefirst/tensor.h` (`EF_INFER_DTYPE_*` are aliases of them); `u64`,
 * `f64` and unknown codes are `EINVAL`.
 *
 * @return 0 on success, or -1 with `errno` set: `EINVAL` for a null or
 *         invalid argument; `ENOMEM` when an allocation fails.
 *
 * # Safety
 * `name` must be NUL-terminated; `shape` must point to `rank` sizes.
 */
int ef_infer_signals_add_input(struct ef_infer_signals *s,
                               const char *name,
                               const size_t *shape,
                               size_t rank,
                               uint32_t dtype);

/**
 * Append an output tensor, with optional quantization.
 *
 * `quant_len` is `0` for an unquantized tensor or `1` for per-tensor
 * quantization; `scale` and `zero_point` (when non-NULL) each carry
 * `quant_len` entries. `zero_point` may be `NULL` for symmetric
 * quantization.
 *
 * A `quant_len` above `1` describes per-channel quantization, which this
 * setter accepts and [`ef_infer_ultralytics_schema`] then refuses with a
 * message naming the tensor.
 *
 * @return 0 on success, or -1 with `errno` set: `EINVAL` for a null or
 *         invalid argument (including a nonzero `quant_len` with a `NULL`
 *         `scale`); `ENOMEM` when an allocation fails.
 *
 * # Safety
 * `name` must be NUL-terminated; `shape` must point to `rank` sizes;
 * `scale`/`zero_point` must point to `quant_len` elements when non-NULL.
 */
int ef_infer_signals_add_output(struct ef_infer_signals *s,
                                const char *name,
                                const size_t *shape,
                                size_t rank,
                                uint32_t dtype,
                                const float *scale,
                                const int32_t *zero_point,
                                size_t quant_len);

/**
 * Insert a metadata key/value pair, as captured verbatim from the model's
 * container format (ONNX `metadata_props`, TFLite `metadata.json`,
 * CoreML's own metadata alongside Ultralytics' props).
 *
 * @return 0 on success, or -1 with `errno` set: `EINVAL` for a null handle
 *         or unreadable string; `ENOMEM` when an allocation fails.
 *
 * # Safety
 * `key` and `value` must be NUL-terminated.
 */
int ef_infer_signals_add_metadata(struct ef_infer_signals *s, const char *key, const char *value);

/**
 * Infer an Ultralytics schema from accumulated signals.
 *
 * @return the schema, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 *         handle; `EBADMSG` for metadata that cannot be interpreted. When
 *         `err_out` is non-NULL, `*err_out` is set to a message the caller
 *         frees with `ef_decoder_string_free`. A caught internal error
 *         leaves `*err_out` untouched and `ef_decoder_last_error_message()`
 *         reads `internal error`.
 *
 * Initialize the `char *` to `NULL` before calling: `*err_out` is left
 * untouched on success and when the message cannot be written. Detect
 * failure from the returned handle, and test `*err_out` separately before
 * reading it:
 *
 * ```c
 * char *err = NULL;
 * ef_inferred_schema *r = ef_infer_ultralytics_schema(s, &err);
 * if (!r) {
 *     fprintf(stderr, "%s\n", err ? err : "(no message)");
 *     ef_decoder_string_free(err); // freeing NULL is a no-op
 * }
 * ```
 *
 * # Safety
 * `s` must be `NULL` or a live handle from this library; `err_out` must be
 * `NULL` or writable.
 */
struct ef_inferred_schema *ef_infer_ultralytics_schema(const struct ef_infer_signals *s,
                                                       char **err_out);

/**
 * The inferred schema as `edgefirst.json` schema v2 JSON.
 *
 * @return the string, freed with `ef_decoder_string_free`, or `NULL` with
 *         `errno` set: `EINVAL` for a `NULL` handle; `EIO` when it cannot
 *         be serialized; `ENOMEM` when it cannot be allocated.
 *
 * # Safety
 * `r` must be `NULL` or a live handle from this library.
 */
char *ef_inferred_schema_json(const struct ef_inferred_schema *r);

/**
 * The inferred class labels as a JSON array of strings, in index order.
 *
 * @return the string, freed with `ef_decoder_string_free`, or `NULL` with
 *         `errno` set: `EINVAL` for a `NULL` handle; `EIO` when it cannot
 *         be serialized; `ENOMEM` when it cannot be allocated.
 *
 * # Safety
 * `r` must be `NULL` or a live handle from this library.
 */
char *ef_inferred_schema_labels_json(const struct ef_inferred_schema *r);

/**
 * A human-readable summary, e.g. "Ultralytics YOLO26 segment, 80 classes".
 *
 * @return the string, freed with `ef_decoder_string_free`, or `NULL` with
 *         `errno` set: `EINVAL` for a `NULL` handle; `ENOMEM` when it
 *         cannot be allocated.
 *
 * # Safety
 * `r` must be `NULL` or a live handle from this library.
 */
char *ef_inferred_schema_description(const struct ef_inferred_schema *r);

/**
 * Free an inferred schema. Freeing `NULL` is a no-op.
 *
 * # Safety
 * `r` must be `NULL` or have come from this library.
 */
void ef_inferred_schema_free(struct ef_inferred_schema *r);

/**
 * Advisory detail for the calling thread's last failing `decoder-capi` call,
 * `""` if none has failed yet.
 *
 * The returned pointer is valid only until this thread's next failing
 * `decoder-capi` call (or the thread's exit); a caller that wants to keep
 * the text must copy it out before calling in again. The string is a log
 * line and is not meant to be parsed. A call that caught an internal panic
 * records `"internal error"`.
 *
 * Every failing call sets `errno`. On Windows it also sets
 * `GetLastError()` to the same value, after `errno`: read
 * `GetLastError()` when the caller's C runtime is not this library's.
 *
 * @return the message; never `NULL`. Sets no `errno`.
 *
 * # Safety
 * The returned pointer must not be read after this thread makes another
 * `decoder-capi` call, or after this thread exits.
 */
const char *ef_decoder_last_error_message(void);

/**
 * The size in bytes of the allocation the calling thread's last failing
 * `decoder-capi` call could not make.
 *
 * Thread-local, set by every failing call, unchanged by a successful one.
 * Read it immediately after the call that failed with `errno` `ENOMEM`,
 * before making another.
 *
 * @return the byte count; `SIZE_MAX` when the size overflowed. 0 when
 *         nothing has failed yet, when the last failure was not an
 *         allocation failure, or when it reported no size. Sets no `errno`.
 *
 * # Safety
 * Safe to call at any time.
 */
size_t ef_decoder_last_error_bytes(void);

/**
 * New empty overrides.
 *
 * @return the overrides, or `NULL` with `errno` set.
 */
struct ef_model_overrides *ef_model_overrides_new(void);

/**
 * Free overrides. `NULL` is a no-op.
 *
 * # Safety
 * `o` must be `NULL` or have come from [`ef_model_overrides_new`].
 */
void ef_model_overrides_free(struct ef_model_overrides *o);

/**
 * Set the override named `key` from its string form:
 *
 * | key | values |
 * |---|---|
 * | `task` | `detect`, `segment`, `semantic` |
 * | `normalize` | `unsigned`, `signed`, `raw`, `imagenet`, or `R,G,B/R,G,B` (mean/std on 0-1 values) |
 * | `resize` | `stretch`, `letterbox`, `letterbox-center`, `letterbox-topleft` |
 * | `decode` | `accurate`, `fast` |
 * | `labels` | comma-separated non-empty class names, e.g. `background,person` |
 *
 * A bare `letterbox` follows the model family's convention.
 * `ef_model_config_describe` prints these keys in the same grammar.
 * `ef_model_config_resolve` checks the number of `labels` only against a
 * class count the model's outputs state (`ERANGE` when it differs);
 * end-to-end detections and class maps state none, so any number is
 * accepted there and the caller checks it.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument, an
 * unknown key or a value outside the key's grammar, `*err_out` (when
 * `err_out` is not `NULL`) then receiving a message listing the accepted
 * forms, freed with `ef_decoder_string_free`; `ENOMEM` when an allocation
 * fails. The overrides are unchanged on failure. A caught internal error
 * leaves `*err_out` untouched and `ef_decoder_last_error_message()` reads
 * `internal error`.
 *
 * # Safety
 * `o` must be `NULL` or live; `key` and `value` `NULL` or NUL-terminated;
 * `err_out` `NULL` or writable.
 */
int ef_model_overrides_set(struct ef_model_overrides *o,
                           const char *key,
                           const char *value,
                           char **err_out);

/**
 * Resolve the configuration of the model at `path` from, in order: an
 * `edgefirst.json` embedded in it, `edgefirst.json`/`labels.txt` beside it,
 * Hugging Face configs embedded in it, `config.json` and
 * `preprocessor_config.json` beside it, Ultralytics metadata in `signals`,
 * Hugging Face input/output names in `signals`, and the defaults; then
 * `overrides`. Each source fills only what the ones before it left unset.
 *
 * `signals` (`NULL` for none) are the model's tensors as the runtime
 * reports them, built as for `ef_infer_ultralytics_schema`; a Hugging Face
 * config needs them to build a schema. `overrides` may be `NULL`.
 *
 * @return the configuration, or `NULL` with `errno` set and, when `err_out`
 * is not `NULL`, a message in `*err_out` freed with `ef_decoder_string_free`
 * (initialise it to `NULL`; it is untouched on success): `ENOMEM` when an
 * allocation fails, `ENOENT` when the
 * file does not exist, `ENODATA` when nothing configures a required piece
 * (the message names it and the override that supplies it), `EBADMSG` for a malformed
 * container or configuration file, `ENOTSUP` for a configuration the
 * library cannot run, `ERANGE` for a `labels` override that names a
 * different number of classes than the model has, `EINVAL` for a `NULL`
 * path or another override that does not apply, otherwise the errno of the
 * failed read. A caught internal error leaves `*err_out` untouched and
 * `ef_decoder_last_error_message()` reads `internal error`.
 *
 * # Safety
 * `path` must be `NULL` or NUL-terminated; `signals` and `overrides` `NULL`
 * or live; `err_out` `NULL` or writable.
 */
struct ef_model_config *ef_model_config_resolve(const char *path,
                                                const struct ef_infer_signals *signals,
                                                const struct ef_model_overrides *overrides,
                                                char **err_out);

/**
 * Free a configuration. `NULL` is a no-op.
 *
 * # Safety
 * `c` must be `NULL` or have come from [`ef_model_config_resolve`].
 */
void ef_model_config_free(struct ef_model_config *c);

/**
 * The output schema as `edgefirst.json` schema v2 JSON, ready for
 * `ef_decoder_params_set_config_json`. Its `input.preprocessing` carries
 * the resolved values when the schema has an input. Freed with
 * `ef_decoder_string_free`; `NULL` for a `NULL` handle.
 *
 * @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 * handle; `EIO` when it cannot be serialized; `ENOMEM` when it cannot be
 * allocated.
 *
 * # Safety
 * `c` must be `NULL` or live.
 */
char *ef_model_config_schema_json(const struct ef_model_config *c);

/**
 * The class labels as a JSON array of strings in channel order, `[]` when
 * no source names them. Leading and trailing whitespace is trimmed from
 * every source, and a source with unusable names is ignored with a note.
 * Freed with `ef_decoder_string_free`; `NULL` for a `NULL` handle.
 *
 * @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 * handle; `EIO` when it cannot be serialized; `ENOMEM` when it cannot be
 * allocated.
 *
 * # Safety
 * `c` must be `NULL` or live.
 */
char *ef_model_config_labels_json(const struct ef_model_config *c);

/**
 * A one-line summary of the model. Freed with `ef_decoder_string_free`;
 * `NULL` for a `NULL` handle.
 *
 * @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 * handle; `ENOMEM` when it cannot be allocated.
 *
 * # Safety
 * `c` must be `NULL` or live.
 */
char *ef_model_config_description(const struct ef_model_config *c);

/**
 * One line per resolved value with its source, newline-separated, for
 * logging, e.g. `resize=stretch [preprocessor_config.json]`. Freed
 * with `ef_decoder_string_free`; `NULL` for a `NULL` handle.
 *
 * @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 * handle; `ENOMEM` when it cannot be allocated.
 *
 * # Safety
 * `c` must be `NULL` or live.
 */
char *ef_model_config_describe(const struct ef_model_config *c);

/**
 * Deviations and skipped files worth logging, newline-separated; empty when
 * there are none. Freed with `ef_decoder_string_free`; `NULL` for a `NULL`
 * handle.
 *
 * @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 * handle; `ENOMEM` when it cannot be allocated.
 *
 * # Safety
 * `c` must be `NULL` or live.
 */
char *ef_model_config_notes(const struct ef_model_config *c);

/**
 * The model family: an `EF_MODEL_FAMILY_*` code.
 *
 * @return 0, or -1 with `errno` `EINVAL` for a `NULL` argument.
 *
 * # Safety
 * `c` must be `NULL` or live; `out` `NULL` or writable.
 */
int ef_model_config_family(const struct ef_model_config *c, uint32_t *out);

/**
 * What the outputs decode to: an `EF_MODEL_TASK_*` code.
 *
 * @return 0, or -1 with `errno` `EINVAL` for a `NULL` argument.
 *
 * # Safety
 * `c` must be `NULL` or live; `out` `NULL` or writable.
 */
int ef_model_config_task(const struct ef_model_config *c, uint32_t *out);

/**
 * The semantic decode mode: an `EF_DECODE_MODE_*` code.
 *
 * @return 0, or -1 with `errno` set: `ENOENT` for a model with no semantic
 * output; `EINVAL` for a `NULL` argument.
 *
 * # Safety
 * `c` must be `NULL` or live; `out` `NULL` or writable.
 */
int ef_model_config_decode_mode(const struct ef_model_config *c, uint32_t *out);

/**
 * Where the value of `field` (an `EF_CONFIG_FIELD_*` code) came from:
 * `*source_out` receives an `EF_CONFIG_SOURCE_*` code and, when
 * `detail_out` is not `NULL`, `*detail_out` the file or field it was read
 * from or the reason for a guess (freed with `ef_decoder_string_free`), or
 * `NULL` when there is none. Neither is written on failure.
 *
 * @return 0, or -1 with `errno` set: `ENOENT` for a field with no value
 * (such as the decode mode of a detection model); `EINVAL` for a `NULL`
 * argument or unknown field; `ENOMEM` when `*detail_out` cannot be
 * allocated.
 *
 * # Safety
 * `c` must be `NULL` or live; `source_out` `NULL` or writable; `detail_out`
 * `NULL` or writable.
 */
int ef_model_config_source(const struct ef_model_config *c,
                           uint32_t field,
                           uint32_t *source_out,
                           char **detail_out);

/**
 * Hugging Face `do_reduce_labels`: `*out` is 1 when the reference dataset
 * drops its background class and shifts the rest down, else 0. Reported,
 * not applied.
 *
 * @return 0, or -1 with `errno` set: `ENOENT` when no source says; `EINVAL`
 * for a `NULL` argument.
 *
 * # Safety
 * `c` must be `NULL` or live; `out` `NULL` or writable.
 */
int ef_model_config_reduce_labels(const struct ef_model_config *c, int *out);

/**
 * The model's input preprocessing, for `ef_convert_options_from_spec` in
 * libedgefirst_image. Its interpolation is the reference pipeline's; the
 * image library runs bicubic and area as bilinear, and
 * `ef_model_config_notes` says so.
 *
 * @return 0, or -1 with `errno` `EINVAL` for a `NULL` argument.
 *
 * # Safety
 * `c` must be `NULL` or live; `out` `NULL` or valid for writes.
 */
int ef_model_config_preprocessing(const struct ef_model_config *c, ef_preprocess_spec *out);

/**
 * New default options: the model's decode mode, content filling the model
 * input.
 *
 * @return the options, or `NULL` with `errno` set.
 */
struct ef_semantic_options *ef_semantic_options_new(void);

/**
 * Free options from [`ef_semantic_options_new`]. `NULL` is a no-op.
 *
 * # Safety
 * `o` must be `NULL` or a live handle, not used afterwards.
 */
void ef_semantic_options_free(struct ef_semantic_options *o);

/**
 * Override the model's decode mode: an `EF_DECODE_MODE_*` code.
 *
 * @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`.
 *
 * # Safety
 * `o` must be `NULL` or a live handle.
 */
int ef_semantic_options_set_mode(struct ef_semantic_options *o, uint32_t mode);

/**
 * Where the image content sits in the model input, as normalized
 * `[xmin, ymin, xmax, ymax]`: the content region of the convert that made
 * the input (`ef_convert_options_content_region` in libedgefirst_image).
 * `NULL` clears it: the image fills the input.
 *
 * @return 0, or -1 with `errno` `EINVAL` for a `NULL` handle.
 *
 * # Safety
 * `o` must be `NULL` or a live handle; `content_region` `NULL` or four
 * floats.
 */
int ef_semantic_options_set_content_region(struct ef_semantic_options *o,
                                           const float *content_region);

/**
 * Number of classes of the model's semantic output: the channel count, 2
 * for a single thresholded channel, 0 for a class map.
 *
 * @return 0, or -1 with `errno` set: `ENOENT` when the model has no
 *         semantic output; `EINVAL` for a `NULL` argument.
 *
 * # Safety
 * `d` must be `NULL` or live; `out` `NULL` or writable.
 */
int ef_decoder_semantic_classes(const ef_decoder *d, size_t *out);

/**
 * Decode the model's semantic segmentation output into `dst`, an `[H, W]`
 * class map of `EF_DTYPE_U8` (up to 256 classes) or `EF_DTYPE_U16`, at any
 * resolution. Each output pixel is mapped through the content region, so
 * letterbox padding is cropped and `dst` covers the original image.
 *
 * `confidence`, when not `NULL`, receives the winning class's probability
 * as an `[H, W]` map of `EF_DTYPE_F32` or `EF_DTYPE_U8` (scaled to 255),
 * computed at the model's resolution and upsampled: approximate, for
 * overlays. `options` may be `NULL` for the defaults.
 *
 * @return 0, or -1 with `errno` set: `ENOENT` when the model has no
 *         semantic output; `EBADMSG` when the tensors do not match it or
 *         cannot hold the result; `EACCES` when an output is not declared
 *         CPU-readable or `dst`/`confidence` not CPU-writable; `ENOMEM`
 *         when an allocation fails; `EINVAL` for a `NULL` argument.
 *
 * # Safety
 * `outputs` must point to `count` live tensor handles; `dst` and
 * `confidence` (when not `NULL`) must be live handles distinct from them
 * and from each other; `options` `NULL` or live.
 */
int ef_decoder_decode_semantic(const ef_decoder *d,
                               const ef_tensor *const *outputs,
                               size_t count,
                               ef_tensor *dst,
                               ef_tensor *confidence,
                               const struct ef_semantic_options *options);

/**
 * Fill `out` with the library's default merge configuration.
 *
 * The default `mode` is `0` (keep-best): the highest-scoring box of each
 * matched group is kept and the boxes it matched are dropped. Set `mode = 1`
 * for the enclosing-union merge.
 *
 * @return 0, or -1 with `errno` `EINVAL` for a `NULL` `out`.
 *
 * # Safety
 * `out` must be writable.
 */
int ef_merge_config_default(ef_merge_config *out);

/**
 * Create an accumulator for a frame of `tiles_total` tiles, merging as
 * `cfg` says, including its `mode`.
 *
 * @return the accumulator, or `NULL` with `errno` set: `EINVAL` for a null
 *         `cfg`, zero tiles, or a `metric` or `mode` value this library does
 *         not know; `ENOMEM` when the accumulator's buffers cannot be
 *         allocated, `ef_decoder_last_error_bytes` then holding the size.
 *
 * # Safety
 * `cfg` must be valid.
 */
struct ef_tiled_frame_accumulator *ef_tiled_frame_accumulator_new(float frame_width,
                                                                  float frame_height,
                                                                  size_t tiles_total,
                                                                  const ef_merge_config *cfg,
                                                                  size_t est_per_tile);

/**
 * Free an accumulator. Freeing `NULL` is a no-op.
 *
 * # Safety
 * `a` must be `NULL` or have come from this library.
 */
void ef_tiled_frame_accumulator_free(struct ef_tiled_frame_accumulator *a);

/**
 * Add one tile's detections.
 *
 * Idempotent per tile index. A duplicate index, an out-of-range one, or a
 * placement from a different plan (its `count` disagreeing with this
 * accumulator's tile total) is ignored and its detections dropped.
 *
 * Use [`ef_tiled_frame_accumulator_is_complete`] to test for completion.
 *
 * @return 1 when the tile was newly accepted, 0 when it was ignored as a
 *         duplicate or foreign placement, or -1 with `errno` set: `EINVAL`
 *         for a bad argument or after finalize; `ENOMEM` when the
 *         detections cannot be stored.
 *
 * # Safety
 * `boxes` must point to `count` elements; `placement` must be valid.
 */
int ef_tiled_frame_accumulator_push_tile(struct ef_tiled_frame_accumulator *a,
                                         const ef_detect_box *boxes,
                                         size_t count,
                                         const ef_tile_placement *placement);

/**
 * Whether every tile has been seen.
 *
 * @return 1 when complete, 0 when not, or -1 with `errno` `EINVAL` for a
 *         `NULL` accumulator or one already finalized.
 *
 * # Safety
 * `a` must be `NULL` or valid.
 */
int ef_tiled_frame_accumulator_is_complete(const struct ef_tiled_frame_accumulator *a);

/**
 * How many tiles are still outstanding.
 *
 * @return the count, or 0 with `errno` `EINVAL` for a `NULL` accumulator or
 *         one already finalized. Set `errno` to 0 before the call to tell
 *         zero outstanding from a failure.
 *
 * # Safety
 * `a` must be `NULL` or valid.
 */
size_t ef_tiled_frame_accumulator_remaining(const struct ef_tiled_frame_accumulator *a);

/**
 * Merge every pushed tile into one detection list.
 *
 * A successful call consumes the accumulator's contents: a second call
 * fails. A failed call keeps them, so the call may be made again.
 *
 * `normalized` non-zero returns frame-normalized coordinates.
 *
 * @return a list the caller frees with `ef_detect_box_list_free`, or `NULL`
 *         with `errno` set: `EINVAL` for a `NULL` accumulator or one already
 *         finalized; `ENOMEM` when the merge cannot allocate; `EIO` on an
 *         internal error.
 *
 * # Safety
 * `a` must be valid.
 */
struct ef_detect_box_list *ef_tiled_frame_accumulator_finalize(struct ef_tiled_frame_accumulator *a,
                                                               int normalized);

/**
 * Lift a tile's detections into frame coordinates.
 *
 * @return a list the caller frees with `ef_detect_box_list_free`, or `NULL`
 *         with `errno` set: `EINVAL` for a `NULL` `placement`, or `NULL`
 *         `boxes` with a non-zero `count`; `ENOMEM` when an allocation
 *         fails.
 *
 * # Safety
 * `boxes` must point to `count` elements; `placement` must be valid.
 */
struct ef_detect_box_list *ef_lift_tile_boxes(const ef_detect_box *boxes,
                                              size_t count,
                                              const ef_tile_placement *placement);

/**
 * Merge overlapping detections that already share one coordinate space,
 * merging as `cfg` says, including its `mode`.
 *
 * @return a list the caller frees with `ef_detect_box_list_free`, or `NULL`
 *         with `errno` set: `EINVAL` for a null `cfg`, a null `boxes` with a
 *         non-zero `count`, or a `metric` or `mode` value this library does
 *         not know; `ENOMEM` when an allocation fails.
 *
 * # Safety
 * `boxes` must point to `count` elements; `cfg` must be valid.
 */
struct ef_detect_box_list *ef_merge_tiled_detections(const ef_detect_box *boxes,
                                                     size_t count,
                                                     const ef_merge_config *cfg);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* EDGEFIRST_DECODER_H */
