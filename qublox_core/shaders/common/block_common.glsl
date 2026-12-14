#ifndef QUBLOX_BLOCK_COMMON_GLSL
#define QUBLOX_BLOCK_COMMON_GLSL

#extension GL_EXT_buffer_reference : require

const uint kVoxelsPerSide = 8u;
const uint kVoxelsPerBlock = 512u;

const uint kBlocksPerChunk = 8192u;
const uint kChunkShift = 13u;
const uint kChunkMask = 0x1FFFu;

layout(buffer_reference, std430, buffer_reference_align = 8) buffer TsdfChunkRef {
  vec2 voxels[];
};

layout(buffer_reference, std430, buffer_reference_align = 8) buffer ColorChunkRef {
  uvec2 voxels[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) buffer OccChunkRef {
  float log_odds[];
};

layout(buffer_reference, std430, buffer_reference_align = 16) buffer FreespaceChunkRef {
  uvec4 voxels[];
};

layout(buffer_reference, std430, buffer_reference_align = 16) buffer EsdfChunkRef {
  ivec4 voxels[];
};

uint chunk_index_of(uint slot) {
  return slot >> kChunkShift;
}

uint chunk_voxel_offset(uint slot, uint local_idx) {
  return ((slot & kChunkMask) << 9u) | local_idx;
}

const uint kEmptyKey = 0xFFFFFFFFu;
const uint kTombstoneKey = 0xFFFFFFFEu;
const uint kInvalidSlot = 0xFFFFFFFFu;
const uint kHashMaxProbe = 128u;

int floor_div8(int a) {
  return (a >= 0) ? (a >> 3) : -(((-a) + 7) >> 3);
}

// Packs 3D signed block index in [-512, +511] into 30 bits (top 2 bits always 00).
// Returns kEmptyKey if out of representable range.
uint pack_block_key(ivec3 b) {
  if (b.x < -512 || b.x > 511 || b.y < -512 || b.y > 511 || b.z < -512 || b.z > 511) {
    return kEmptyKey;
  }
  uint ux = uint(b.x + 512) & 0x3FFu;
  uint uy = uint(b.y + 512) & 0x3FFu;
  uint uz = uint(b.z + 512) & 0x3FFu;
  return ux | (uy << 10u) | (uz << 20u);
}

ivec3 unpack_block_key(uint key) {
  int bx = int(key & 0x3FFu) - 512;
  int by = int((key >> 10u) & 0x3FFu) - 512;
  int bz = int((key >> 20u) & 0x3FFu) - 512;
  return ivec3(bx, by, bz);
}

uint hash_u32(uint x) {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

// Matches upstream nvblox VoxelBlock voxels[x][y][z] layout (x-major, z-minor).
uint linear_voxel_index(uint vx, uint vy, uint vz) {
  return (vx * 8u + vy) * 8u + vz;
}

uvec3 voxel_coords_from_linear(uint linear_idx) {
  uint vx = linear_idx >> 6u;
  uint vy = (linear_idx >> 3u) & 7u;
  uint vz = linear_idx & 7u;
  return uvec3(vx, vy, vz);
}

// Matches upstream nvblox WeightingFunction (weighting_function_impl.h).
const float kWeightEpsilon = 1e-2;

float compute_dropoff(float measured_depth, float voxel_depth, float truncation_distance) {
  if (truncation_distance <= kWeightEpsilon) {
    return 0.0;
  }
  if (voxel_depth > measured_depth) {
    float dist_behind = voxel_depth - measured_depth;
    if (dist_behind > truncation_distance) {
      return 0.0;
    }
    return (truncation_distance - dist_behind) / truncation_distance;
  }
  return 1.0;
}

float compute_inverse_square(float measured_depth, float voxel_depth, float truncation_distance) {
  if (voxel_depth <= kWeightEpsilon) {
    return 1.0;
  }
  if (voxel_depth - measured_depth >= truncation_distance) {
    return 0.0;
  }
  return 1.0 / (voxel_depth * voxel_depth);
}

float compute_tsdf_distance_penalty(float measured_depth, float voxel_depth, float truncation_distance) {
  float tsdf_distance = measured_depth - voxel_depth;
  if (abs(tsdf_distance) >= truncation_distance) {
    return 0.1;
  }
  return 1.0;
}

float compute_linear_with_max(float voxel_depth) {
  return (voxel_depth > 1.0) ? (1.0 / voxel_depth) : 1.0;
}

float evaluate_weighting_function(
    uint mode, float measured_depth, float voxel_depth, float truncation_distance) {
  if (mode == 0u) {
    return 1.0;
  } else if (mode == 1u) {
    return compute_dropoff(measured_depth, voxel_depth, truncation_distance);
  } else if (mode == 2u) {
    return compute_inverse_square(measured_depth, voxel_depth, truncation_distance);
  } else if (mode == 3u) {
    return compute_inverse_square(measured_depth, voxel_depth, truncation_distance) *
           compute_dropoff(measured_depth, voxel_depth, truncation_distance);
  } else if (mode == 4u) {
    return compute_inverse_square(measured_depth, voxel_depth, truncation_distance) *
           compute_tsdf_distance_penalty(measured_depth, voxel_depth, truncation_distance);
  } else if (mode == 5u) {
    return compute_linear_with_max(voxel_depth);
  }
  return 1.0;
}

#endif
