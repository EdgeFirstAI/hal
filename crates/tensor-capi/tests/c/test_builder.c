// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0
//
// The builder as a C caller uses it: chained, with a single check at the end.

#include <errno.h>
#include <stdio.h>

#include "edgefirst/tensor.h"

int main(void) {
  int failures = 0;

  // A valid chain, with one check at the end.
  {
    ef_tensor_builder *b = ef_tensor_builder_new();
    uint64_t dims[2] = {4, 4};
    int64_t strides[2] = {4, 1};
    ef_tensor_builder_dtype(b, 0 /* U8 */);
    ef_tensor_builder_shape(b, dims, 2);
    ef_tensor_builder_strides(b, strides, 2);
    ef_tensor_builder_storage(b, 0 /* Mem */);
    ef_tensor_builder_format(b, "");
    if (ef_tensor_builder_error(b) != 0) {
      fprintf(stderr, "valid chain reported error %d\n", ef_tensor_builder_error(b));
      failures++;
    }
    ef_tensor_builder_free(b);
  }

  // A fault in the middle of a chain is reported at the end.
  {
    ef_tensor_builder *b = ef_tensor_builder_new();
    uint64_t dims[2] = {4, 4};
    ef_tensor_builder_dtype(b, 9999); // invalid
    ef_tensor_builder_shape(b, dims, 2);
    ef_tensor_builder_storage(b, 0);
    if (ef_tensor_builder_error(b) == 0) {
      fprintf(stderr, "a mid-chain fault was lost\n");
      failures++;
    }
    ef_tensor_builder_free(b);
  }

  // A refused setter returns -1 and sets errno; the terminal call reports
  // the same errno with NULL.
  {
    ef_tensor_builder *b = ef_tensor_builder_new();
    errno = 0;
    int rc = ef_tensor_builder_dtype(b, 9999);
    if (!(rc == -1 && errno == EINVAL)) {
      fprintf(stderr, "a refused setter returned %d with errno %d\n", rc, errno);
      failures++;
    }
    errno = 0;
    if (ef_tensor_builder_alloc(b) != NULL || errno != EINVAL) {
      fprintf(stderr, "alloc on a failed builder set errno %d\n", errno);
      failures++;
    }
    ef_tensor_builder_free(b);
  }

  ef_tensor_builder_free(NULL); // no-op, like free(3)

  return failures == 0 ? 0 : 1;
}
