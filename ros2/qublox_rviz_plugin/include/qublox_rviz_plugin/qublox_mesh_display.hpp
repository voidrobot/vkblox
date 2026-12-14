// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include <OgreManualObject.h>
#include <OgreMaterial.h>
#include <OgreSceneNode.h>
#include <qublox_msgs/msg/mesh.hpp>
#include <rviz_common/message_filter_display.hpp>
#include <rviz_common/properties/bool_property.hpp>
#include <rviz_common/properties/float_property.hpp>

#include <cstdint>
#include <string>
#include <unordered_map>

namespace qublox::rviz {

struct BlockKey {
  int32_t x = 0;
  int32_t y = 0;
  int32_t z = 0;
  bool operator==(const BlockKey& rhs) const { return x == rhs.x && y == rhs.y && z == rhs.z; }
};

struct BlockKeyHash {
  size_t operator()(const BlockKey& k) const noexcept {
    const uint64_t h1 = static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ull;
    const uint64_t h2 = static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ull;
    const uint64_t h3 = static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ull;
    return static_cast<size_t>(h1 ^ h2 ^ h3);
  }
};

class QubloxMeshDisplay : public rviz_common::MessageFilterDisplay<qublox_msgs::msg::Mesh> {
  Q_OBJECT

 public:
  QubloxMeshDisplay();
  ~QubloxMeshDisplay() override;

 protected:
  void onInitialize() override;
  void reset() override;
  void processMessage(qublox_msgs::msg::Mesh::ConstSharedPtr msg) override;

 private Q_SLOTS:
  void updateCeilingOptions();

 private:  // NOLINT(readability-redundant-access-specifiers) - ends Qt Q_SLOTS section
  void clear_all_blocks();
  void ensure_material();
  void rebuild_block_object(const BlockKey& key, const qublox_msgs::msg::MeshBlock& block);

  rviz_common::properties::BoolProperty* cut_ceiling_property_ = nullptr;
  rviz_common::properties::FloatProperty* ceiling_height_property_ = nullptr;

  std::string material_name_;
  Ogre::MaterialPtr material_;
  float block_size_m_ = 0.4f;
  std::unordered_map<BlockKey, Ogre::ManualObject*, BlockKeyHash> block_objects_;
};

}  // namespace qublox::rviz
