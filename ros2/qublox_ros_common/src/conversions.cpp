#include "qublox_ros_common/conversions.hpp"

#include <cmath>
#include <cstring>

namespace qublox::ros {

bool depth_image_from_ros(const sensor_msgs::msg::Image& msg, DepthImage& out) {
  const int w = static_cast<int>(msg.width);
  const int h = static_cast<int>(msg.height);
  if (w <= 0 || h <= 0) return false;
  out.width = w;
  out.height = h;
  out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));

  if (msg.encoding == "32FC1") {
    for (int y = 0; y < h; ++y) {
      const uint8_t* row = msg.data.data() + static_cast<size_t>(y) * msg.step;
      float* dst = out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      std::memcpy(dst, row, static_cast<size_t>(w) * sizeof(float));
      for (int x = 0; x < w; ++x) {
        if (!std::isfinite(dst[x]) || dst[x] <= 0.0f) {
          dst[x] = 0.0f;
        }
      }
    }
    return true;
  }

  if (msg.encoding == "16UC1") {
    for (int y = 0; y < h; ++y) {
      const auto* row =
          reinterpret_cast<const uint16_t*>(msg.data.data() + static_cast<size_t>(y) * msg.step);
      float* dst = out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      for (int x = 0; x < w; ++x) {
        const uint16_t raw = row[x];
        dst[x] = (raw == 0u || raw == 65535u) ? 0.0f : (static_cast<float>(raw) * 0.001f);
      }
    }
    return true;
  }

  return false;
}

bool color_image_from_ros(const sensor_msgs::msg::Image& msg, ColorImage& out) {
  const int w = static_cast<int>(msg.width);
  const int h = static_cast<int>(msg.height);
  if (w <= 0 || h <= 0) return false;
  out.width = w;
  out.height = h;
  out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));

  if (msg.encoding == "rgb8" || msg.encoding == "bgr8") {
    const bool is_bgr = (msg.encoding == "bgr8");
    for (int y = 0; y < h; ++y) {
      const uint8_t* row = msg.data.data() + static_cast<size_t>(y) * msg.step;
      uint32_t* dst = out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      for (int x = 0; x < w; ++x) {
        const uint8_t c0 = row[x * 3 + 0];
        const uint8_t c1 = row[x * 3 + 1];
        const uint8_t c2 = row[x * 3 + 2];
        dst[x] = is_bgr ? pack_rgba8(c2, c1, c0, 255u) : pack_rgba8(c0, c1, c2, 255u);
      }
    }
    return true;
  }

  if (msg.encoding == "rgba8" || msg.encoding == "bgra8") {
    const bool is_bgra = (msg.encoding == "bgra8");
    for (int y = 0; y < h; ++y) {
      const uint8_t* row = msg.data.data() + static_cast<size_t>(y) * msg.step;
      uint32_t* dst = out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      for (int x = 0; x < w; ++x) {
        const uint8_t c0 = row[x * 4 + 0];
        const uint8_t c1 = row[x * 4 + 1];
        const uint8_t c2 = row[x * 4 + 2];
        const uint8_t c3 = row[x * 4 + 3];
        dst[x] = is_bgra ? pack_rgba8(c2, c1, c0, c3) : pack_rgba8(c0, c1, c2, c3);
      }
    }
    return true;
  }

  return false;
}

bool mask_image_from_ros(const sensor_msgs::msg::Image& msg, MaskImage& out) {
  const int w = static_cast<int>(msg.width);
  const int h = static_cast<int>(msg.height);
  if (w <= 0 || h <= 0) return false;
  if (msg.encoding != "mono8" && msg.encoding != "8UC1") return false;
  out.width = w;
  out.height = h;
  out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
  for (int y = 0; y < h; ++y) {
    const uint8_t* row = msg.data.data() + static_cast<size_t>(y) * msg.step;
    uint8_t* dst = out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
    std::memcpy(dst, row, static_cast<size_t>(w));
  }
  return true;
}

Camera camera_from_ros(const sensor_msgs::msg::CameraInfo& msg) {
  Camera cam{};
  cam.fx = static_cast<float>(msg.k[0]);
  cam.cx = static_cast<float>(msg.k[2]);
  cam.fy = static_cast<float>(msg.k[4]);
  cam.cy = static_cast<float>(msg.k[5]);
  cam.width = static_cast<int>(msg.width);
  cam.height = static_cast<int>(msg.height);
  return cam;
}

Transform transform_from_ros(const geometry_msgs::msg::TransformStamped& msg) {
  const auto& t = msg.transform.translation;
  const auto& r = msg.transform.rotation;
  return Transform::from_translation_quaternion(
      Vec3f{static_cast<float>(t.x), static_cast<float>(t.y), static_cast<float>(t.z)},
      Quatf{static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.z),
            static_cast<float>(r.w)});
}

qublox_msgs::msg::DistanceMapSlice slice_to_ros(
    const EsdfSlice2D& slice,
    const std_msgs::msg::Header& header,
    float slice_height_m) {
  qublox_msgs::msg::DistanceMapSlice msg{};
  msg.header = header;
  msg.resolution = slice.voxel_size;
  msg.width = static_cast<uint32_t>(slice.width);
  msg.height = static_cast<uint32_t>(slice.height);
  msg.origin.x = slice.min_x;
  msg.origin.y = slice.min_y;
  msg.origin.z = slice_height_m;
  msg.unknown_value = kEsdfUnknownDistance;
  msg.data = slice.distances;
  return msg;
}

nav_msgs::msg::OccupancyGrid slice_to_occupancy_grid(
    const EsdfSlice2D& slice,
    const std_msgs::msg::Header& header,
    float slice_height_m,
    float max_cost_distance_m) {
  nav_msgs::msg::OccupancyGrid msg{};
  msg.header = header;
  msg.info.map_load_time = header.stamp;
  msg.info.resolution = slice.voxel_size;
  msg.info.width = static_cast<uint32_t>(slice.width);
  msg.info.height = static_cast<uint32_t>(slice.height);
  msg.info.origin.position.x = slice.min_x;
  msg.info.origin.position.y = slice.min_y;
  msg.info.origin.position.z = slice_height_m;
  msg.info.origin.orientation.w = 1.0;

  const size_t n = slice.distances.size();
  msg.data.resize(n, static_cast<int8_t>(-1));
  const float inv_max = (max_cost_distance_m > 1e-4f) ? (1.0f / max_cost_distance_m) : 1.0f;

  for (size_t i = 0; i < n; ++i) {
    const float d = slice.distances[i];
    if (!std::isfinite(d) || d <= kEsdfUnknownDistance * 0.5f) {
      msg.data[i] = static_cast<int8_t>(-1);
    } else if (d <= 0.0f) {
      msg.data[i] = static_cast<int8_t>(100);
    } else if (d >= max_cost_distance_m) {
      msg.data[i] = static_cast<int8_t>(0);
    } else {
      const float ratio = 1.0f - (d * inv_max);
      const int val = static_cast<int>(std::lround(ratio * 99.0f));
      msg.data[i] = static_cast<int8_t>(val < 1 ? 1 : (val > 99 ? 99 : val));
    }
  }
  return msg;
}

qublox_msgs::msg::Mesh mesh_to_ros(
    const io::TriangleMesh& mesh,
    const std_msgs::msg::Header& header,
    float block_size_m) {
  qublox_msgs::msg::Mesh msg{};
  msg.header = header;
  msg.block_size_m = block_size_m;
  msg.clear = true;
  if (mesh.vertices.empty()) {
    return msg;
  }

  qublox_msgs::msg::Index3D bidx{};
  bidx.x = 0;
  bidx.y = 0;
  bidx.z = 0;
  msg.block_indices.push_back(bidx);

  qublox_msgs::msg::MeshBlock blk{};
  const size_t nverts = mesh.vertices.size();
  blk.vertices.resize(nverts);
  blk.normals.resize(nverts);
  blk.colors.resize(nverts);
  blk.triangles.resize(nverts);

  for (size_t i = 0; i < nverts; ++i) {
    blk.vertices[i].x = mesh.vertices[i].x;
    blk.vertices[i].y = mesh.vertices[i].y;
    blk.vertices[i].z = mesh.vertices[i].z;

    blk.normals[i].x = mesh.normals[i].x;
    blk.normals[i].y = mesh.normals[i].y;
    blk.normals[i].z = mesh.normals[i].z;

    uint8_t r = 180, g = 180, b = 180, a = 255;
    if (i < mesh.rgba_colors.size()) {
      unpack_rgba8(mesh.rgba_colors[i], r, g, b, a);
    }
    blk.colors[i].r = static_cast<float>(r) / 255.0f;
    blk.colors[i].g = static_cast<float>(g) / 255.0f;
    blk.colors[i].b = static_cast<float>(b) / 255.0f;
    blk.colors[i].a = static_cast<float>(a) / 255.0f;

    blk.triangles[i] = static_cast<int32_t>(i);
  }
  msg.blocks.push_back(std::move(blk));
  return msg;
}

qublox_msgs::msg::Mesh mesh_blocks_to_ros(
    const std::vector<gpu::MeshBlockData>& blocks,
    const std_msgs::msg::Header& header,
    float block_size_m,
    bool clear) {
  qublox_msgs::msg::Mesh msg{};
  msg.header = header;
  msg.block_size_m = block_size_m;
  msg.clear = clear;
  msg.block_indices.reserve(blocks.size());
  msg.blocks.reserve(blocks.size());

  for (const auto& b : blocks) {
    qublox_msgs::msg::Index3D bidx{};
    bidx.x = b.block_index.x;
    bidx.y = b.block_index.y;
    bidx.z = b.block_index.z;
    msg.block_indices.push_back(bidx);

    qublox_msgs::msg::MeshBlock blk{};
    const size_t nverts = b.mesh.vertices.size();
    blk.vertices.resize(nverts);
    blk.normals.resize(nverts);
    blk.colors.resize(nverts);
    blk.triangles.resize(nverts);

    for (size_t i = 0; i < nverts; ++i) {
      blk.vertices[i].x = b.mesh.vertices[i].x;
      blk.vertices[i].y = b.mesh.vertices[i].y;
      blk.vertices[i].z = b.mesh.vertices[i].z;

      blk.normals[i].x = b.mesh.normals[i].x;
      blk.normals[i].y = b.mesh.normals[i].y;
      blk.normals[i].z = b.mesh.normals[i].z;

      uint8_t r = 180, g = 180, b_c = 180, a = 255;
      if (i < b.mesh.rgba_colors.size()) {
        unpack_rgba8(b.mesh.rgba_colors[i], r, g, b_c, a);
      }
      blk.colors[i].r = static_cast<float>(r) / 255.0f;
      blk.colors[i].g = static_cast<float>(g) / 255.0f;
      blk.colors[i].b = static_cast<float>(b_c) / 255.0f;
      blk.colors[i].a = static_cast<float>(a) / 255.0f;

      blk.triangles[i] = static_cast<int32_t>(i);
    }
    msg.blocks.push_back(std::move(blk));
  }

  return msg;
}

visualization_msgs::msg::Marker mesh_to_marker(
    const io::TriangleMesh& mesh,
    const std_msgs::msg::Header& header) {
  visualization_msgs::msg::Marker marker{};
  marker.header = header;
  marker.ns = "qublox_mesh";
  marker.id = 0;
  marker.type = visualization_msgs::msg::Marker::TRIANGLE_LIST;
  marker.action = visualization_msgs::msg::Marker::ADD;
  marker.scale.x = 1.0;
  marker.scale.y = 1.0;
  marker.scale.z = 1.0;
  marker.color.a = 1.0f;

  const size_t nverts = mesh.vertices.size();
  marker.points.resize(nverts);
  marker.colors.resize(nverts);
  for (size_t i = 0; i < nverts; ++i) {
    marker.points[i].x = mesh.vertices[i].x;
    marker.points[i].y = mesh.vertices[i].y;
    marker.points[i].z = mesh.vertices[i].z;

    uint8_t r = 180, g = 180, b = 180, a = 255;
    if (i < mesh.rgba_colors.size()) {
      unpack_rgba8(mesh.rgba_colors[i], r, g, b, a);
    }
    marker.colors[i].r = static_cast<float>(r) / 255.0f;
    marker.colors[i].g = static_cast<float>(g) / 255.0f;
    marker.colors[i].b = static_cast<float>(b) / 255.0f;
    marker.colors[i].a = static_cast<float>(a) / 255.0f;
  }
  return marker;
}

}  // namespace qublox::ros
