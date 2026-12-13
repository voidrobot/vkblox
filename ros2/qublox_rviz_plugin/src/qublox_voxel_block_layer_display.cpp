#include "qublox_rviz_plugin/qublox_voxel_block_layer_display.hpp"

#include <pluginlib/class_list_macros.hpp>

#include <algorithm>
#include <vector>

namespace qublox::rviz {

QubloxVoxelBlockLayerDisplay::QubloxVoxelBlockLayerDisplay() {
  cut_ceiling_property_ = new rviz_common::properties::BoolProperty(
      "Cut Ceiling", false,
      "Hide voxels above Ceiling Height.",
      this, SLOT(updateCeilingOptions()));
  ceiling_height_property_ = new rviz_common::properties::FloatProperty(
      "Ceiling Height", 1.5f,
      "Maximum Z height (m) of rendered voxels when Cut Ceiling is enabled.",
      this, SLOT(updateCeilingOptions()));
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
  last_msg_.reset();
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
  if (!last_msg_) {
    return;
  }

  const float vs = (last_msg_->voxel_size_m > 1e-4f) ? last_msg_->voxel_size_m : 0.05f;
  cloud_->setDimensions(vs, vs, vs);

  const bool cut_ceiling = cut_ceiling_property_ ? cut_ceiling_property_->getBool() : false;
  const float ceiling_z = ceiling_height_property_ ? ceiling_height_property_->getFloat() : 1.5f;

  std::vector<rviz_rendering::PointCloud::Point> pts;
  for (const auto& blk : last_msg_->blocks) {
    const size_t n = blk.centers.size();
    const bool has_colors = (blk.colors.size() == n);
    for (size_t i = 0; i < n; ++i) {
      const auto& p = blk.centers[i];
      if (cut_ceiling && p.z > ceiling_z) {
        continue;
      }
      rviz_rendering::PointCloud::Point pt{};
      pt.position = Ogre::Vector3(p.x, p.y, p.z);
      if (has_colors) {
        const auto& c = blk.colors[i];
        pt.color = Ogre::ColourValue(c.r, c.g, c.b, c.a);
      } else {
        pt.color = Ogre::ColourValue(0.15f, 0.95f, 0.25f, 0.9f);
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
  if (!context_->getFrameManager()->getTransform(
          msg->header.frame_id, msg->header.stamp, position, orientation)) {
    return;
  }

  scene_node_->setPosition(position);
  scene_node_->setOrientation(orientation);
  last_msg_ = msg;
  rebuild_cloud();
}

}  // namespace qublox::rviz

PLUGINLIB_EXPORT_CLASS(qublox::rviz::QubloxVoxelBlockLayerDisplay, rviz_common::Display)
