// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "qublox_rviz_plugin/qublox_voxel_block_layer_display.hpp"

#include <pluginlib/class_list_macros.hpp>

#include <algorithm>
#include <vector>

namespace qublox::rviz {

QubloxVoxelBlockLayerDisplay::QubloxVoxelBlockLayerDisplay() {
  cut_ceiling_property_ = new rviz_common::properties::BoolProperty(
      "Cut Ceiling", false, "Hide voxels above Ceiling Height.", this,
      SLOT(updateCeilingOptions()));
  ceiling_height_property_ = new rviz_common::properties::FloatProperty(
      "Ceiling Height", 1.5f,
      "Maximum Z height (m) of rendered voxels when Cut Ceiling is enabled.", this,
      SLOT(updateCeilingOptions()));
}

QubloxVoxelBlockLayerDisplay::~QubloxVoxelBlockLayerDisplay() {
  if (cloud_) {
    scene_node_->detachObject(cloud_.get());
    cloud_.reset();
  }
}

void QubloxVoxelBlockLayerDisplay::onInitialize() {
  MFDClass::onInitialize();
  cloud_ = std::make_unique<rviz_rendering::PointCloud>();
  cloud_->setRenderMode(rviz_rendering::PointCloud::RM_BOXES);
  cloud_->setAlpha(0.9f);
  scene_node_->attachObject(cloud_.get());
}

void QubloxVoxelBlockLayerDisplay::reset() {
  MFDClass::reset();
  block_cache_.clear();
  if (cloud_) {
    cloud_->clear();
  }
}

void QubloxVoxelBlockLayerDisplay::updateCeilingOptions() {
  rebuild_cloud();
}

void QubloxVoxelBlockLayerDisplay::rebuild_cloud() {
  if (!cloud_) {
    return;
  }
  cloud_->clear();
  if (block_cache_.empty()) {
    return;
  }

  const float vs = (voxel_size_m_ > 1e-4f) ? voxel_size_m_ : 0.05f;
  cloud_->setDimensions(vs, vs, vs);

  const bool cut_ceiling = cut_ceiling_property_ ? cut_ceiling_property_->getBool() : false;
  const float ceiling_z = ceiling_height_property_ ? ceiling_height_property_->getFloat() : 1.5f;

  std::vector<rviz_rendering::PointCloud::Point> pts;
  for (const auto& [key, blk] : block_cache_) {
    const size_t n = blk.centers.size();
    const bool has_colors = (blk.colors.size() == n);
    for (size_t i = 0; i < n; ++i) {
      const auto& p = blk.centers[i];
      if (cut_ceiling && p.z > ceiling_z) {
        continue;
      }
      rviz_rendering::PointCloud::Point pt;
      pt.position = Ogre::Vector3(p.x, p.y, p.z);
      if (has_colors) {
        const auto& c = blk.colors[i];
        pt.color = Ogre::ColourValue(c.r, c.g, c.b, c.a);
      } else {
        pt.color = Ogre::ColourValue(1.0f, 0.0f, 0.0f, 1.0f);
      }
      pts.push_back(pt);
    }
  }

  if (!pts.empty()) {
    cloud_->addPoints(pts.begin(), pts.end());
  }
}

void QubloxVoxelBlockLayerDisplay::processMessage(
    qublox_msgs::msg::VoxelBlockLayer::ConstSharedPtr msg) {
  Ogre::Vector3 position;
  Ogre::Quaternion orientation;
  if (!context_->getFrameManager()->getTransform(msg->header.frame_id, msg->header.stamp, position,
                                                 orientation)) {
    return;
  }

  scene_node_->setPosition(position);
  scene_node_->setOrientation(orientation);
  if (msg->voxel_size_m > 1e-4f) {
    voxel_size_m_ = msg->voxel_size_m;
  }
  if (msg->clear) {
    block_cache_.clear();
  }
  const size_t nblocks = msg->blocks.size();
  const bool has_indices = (msg->block_indices.size() == nblocks);
  for (size_t i = 0; i < nblocks; ++i) {
    auto key = static_cast<uint64_t>(i);
    if (has_indices) {
      const auto& idx = msg->block_indices[i];
      key = (static_cast<uint64_t>(static_cast<uint32_t>(idx.x + 1048576)) << 42u) |
            (static_cast<uint64_t>(static_cast<uint32_t>(idx.y + 1048576)) << 21u) |
            static_cast<uint64_t>(static_cast<uint32_t>(idx.z + 1048576));
    }
    if (msg->blocks[i].centers.empty()) {
      block_cache_.erase(key);
    } else {
      block_cache_[key] = msg->blocks[i];
    }
  }
  rebuild_cloud();
}

}  // namespace qublox::rviz

PLUGINLIB_EXPORT_CLASS(qublox::rviz::QubloxVoxelBlockLayerDisplay, rviz_common::Display)
