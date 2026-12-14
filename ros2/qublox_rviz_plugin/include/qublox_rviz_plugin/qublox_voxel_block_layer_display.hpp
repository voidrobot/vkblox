// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include <OgreSceneNode.h>
#include <qublox_msgs/msg/voxel_block_layer.hpp>
#include <rviz_common/message_filter_display.hpp>
#include <rviz_common/properties/bool_property.hpp>
#include <rviz_common/properties/float_property.hpp>
#include <rviz_rendering/objects/point_cloud.hpp>

#include <cstdint>
#include <memory>
#include <unordered_map>

namespace qublox::rviz {

class QubloxVoxelBlockLayerDisplay
    : public rviz_common::MessageFilterDisplay<qublox_msgs::msg::VoxelBlockLayer> {
  Q_OBJECT

 public:
  QubloxVoxelBlockLayerDisplay();
  ~QubloxVoxelBlockLayerDisplay() override;

 protected:
  void onInitialize() override;
  void reset() override;
  void processMessage(qublox_msgs::msg::VoxelBlockLayer::ConstSharedPtr msg) override;

 private Q_SLOTS:
  void updateCeilingOptions();

 private:  // NOLINT(readability-redundant-access-specifiers) - ends Qt Q_SLOTS section
  void rebuild_cloud();

  rviz_common::properties::BoolProperty* cut_ceiling_property_ = nullptr;
  rviz_common::properties::FloatProperty* ceiling_height_property_ = nullptr;

  std::unique_ptr<rviz_rendering::PointCloud> cloud_;
  float voxel_size_m_ = 0.05f;
  std::unordered_map<uint64_t, qublox_msgs::msg::VoxelBlock> block_cache_;
};

}  // namespace qublox::rviz
