// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox_rviz_plugin/vkblox_mesh_display.hpp"

#include <OgreMaterialManager.h>
#include <OgreSceneManager.h>
#include <OgreTechnique.h>
#include <pluginlib/class_list_macros.hpp>

#include <algorithm>
#include <atomic>

namespace vkblox::rviz {

VkbloxMeshDisplay::VkbloxMeshDisplay() {
  cut_ceiling_property_ = new rviz_common::properties::BoolProperty(
      "Cut Ceiling", true,
      "Hide mesh blocks above Ceiling Height so indoor scenes remain visible from above.", this,
      SLOT(updateCeilingOptions()));
  ceiling_height_property_ = new rviz_common::properties::FloatProperty(
      "Ceiling Height", 2.5f,
      "Maximum Z height (m) of rendered blocks when Cut Ceiling is enabled.", this,
      SLOT(updateCeilingOptions()));
}

VkbloxMeshDisplay::~VkbloxMeshDisplay() {
  clear_all_blocks();
  if (material_) {
    Ogre::MaterialManager::getSingleton().remove(material_->getName());
    material_.reset();
  }
}

void VkbloxMeshDisplay::ensure_material() {
  // Upstream nvblox_plugin_visual.cpp L275 uses built-in "BaseWhiteNoLighting"
  // (backface culling CULL_CLOCKWISE, unlit vertex colors).
  material_name_ = "BaseWhiteNoLighting";
}

void VkbloxMeshDisplay::clear_all_blocks() {
  if (scene_manager_ != nullptr) {
    for (auto& kv : block_objects_) {
      if (kv.second != nullptr) {
        scene_manager_->destroyManualObject(kv.second);
      }
    }
  }
  block_objects_.clear();
}

void VkbloxMeshDisplay::onInitialize() {
  MFDClass::onInitialize();
  ensure_material();
}

void VkbloxMeshDisplay::reset() {
  MFDClass::reset();
  clear_all_blocks();
}

void VkbloxMeshDisplay::updateCeilingOptions() {
  const bool cut_ceiling = cut_ceiling_property_ ? cut_ceiling_property_->getBool() : true;
  const float ceiling_z = ceiling_height_property_ ? ceiling_height_property_->getFloat() : 2.5f;
  for (auto& kv : block_objects_) {
    if (kv.second == nullptr)
      continue;
    const bool visible =
        !cut_ceiling || (static_cast<float>(kv.first.z) * block_size_m_ <= ceiling_z);
    kv.second->setVisible(visible);
  }
}

void VkbloxMeshDisplay::rebuild_block_object(const BlockKey& key,
                                             const vkblox_msgs::msg::MeshBlock& block) {
  ensure_material();
  const size_t nverts = block.vertices.size();
  const bool has_colors = (block.colors.size() == nverts);

  Ogre::ManualObject* obj = nullptr;
  bool is_new = true;
  auto it = block_objects_.find(key);
  if (it != block_objects_.end()) {
    obj = it->second;
    is_new = false;
  } else {
    obj = scene_manager_->createManualObject();
    scene_node_->attachObject(obj);
    block_objects_.emplace(key, obj);
  }

  obj->estimateVertexCount(nverts);
  obj->estimateIndexCount(block.triangles.size());
  if (is_new) {
    obj->begin(material_name_, Ogre::RenderOperation::OT_TRIANGLE_LIST);
  } else {
    obj->beginUpdate(0);
  }

  for (size_t i = 0; i < nverts; ++i) {
    const auto& v = block.vertices[i];
    obj->position(v.x, v.y, v.z);
    if (has_colors) {
      const auto& c = block.colors[i];
      obj->colour(c.r, c.g, c.b);
    }
  }
  for (int32_t idx : block.triangles) {
    if (idx >= 0 && static_cast<size_t>(idx) < nverts) {
      obj->index(static_cast<uint32_t>(idx));
    }
  }
  obj->end();

  const bool cut_ceiling = cut_ceiling_property_ ? cut_ceiling_property_->getBool() : true;
  const float ceiling_z = ceiling_height_property_ ? ceiling_height_property_->getFloat() : 2.5f;
  obj->setVisible(!cut_ceiling || (static_cast<float>(key.z) * block_size_m_ <= ceiling_z));
}

void VkbloxMeshDisplay::processMessage(vkblox_msgs::msg::Mesh::ConstSharedPtr msg) {
  Ogre::Vector3 position;
  Ogre::Quaternion orientation;
  if (!context_->getFrameManager()->getTransform(msg->header.frame_id, msg->header.stamp, position,
                                                 orientation)) {
    return;
  }

  scene_node_->setPosition(position);
  scene_node_->setOrientation(orientation);
  if (msg->block_size_m > 1e-4f) {
    block_size_m_ = msg->block_size_m;
  }

  if (msg->clear) {
    clear_all_blocks();
  }

  const size_t nblocks = std::min(msg->block_indices.size(), msg->blocks.size());
  for (size_t bi = 0; bi < nblocks; ++bi) {
    const auto& bidx = msg->block_indices[bi];
    const auto& block = msg->blocks[bi];
    const BlockKey key{bidx.x, bidx.y, bidx.z};

    if (block.triangles.empty() || block.vertices.empty()) {
      auto it = block_objects_.find(key);
      if (it != block_objects_.end()) {
        if (it->second != nullptr) {
          scene_manager_->destroyManualObject(it->second);
        }
        block_objects_.erase(it);
      }
      continue;
    }

    rebuild_block_object(key, block);
  }
}

}  // namespace vkblox::rviz

PLUGINLIB_EXPORT_CLASS(vkblox::rviz::VkbloxMeshDisplay, rviz_common::Display)
