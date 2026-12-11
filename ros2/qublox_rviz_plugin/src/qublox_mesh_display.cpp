#include "qublox_rviz_plugin/qublox_mesh_display.hpp"

#include <OgreSceneManager.h>
#include <pluginlib/class_list_macros.hpp>

#include <algorithm>

namespace qublox::rviz {

QubloxMeshDisplay::~QubloxMeshDisplay() {
  clear_all_blocks();
}

void QubloxMeshDisplay::clear_all_blocks() {
  if (scene_manager_ != nullptr) {
    for (auto& kv : block_objects_) {
      if (kv.second != nullptr) {
        scene_manager_->destroyManualObject(kv.second);
      }
    }
  }
  block_objects_.clear();
}

void QubloxMeshDisplay::onInitialize() {
  MFDClass::onInitialize();
}

void QubloxMeshDisplay::reset() {
  MFDClass::reset();
  clear_all_blocks();
}

void QubloxMeshDisplay::processMessage(qublox_msgs::msg::Mesh::ConstSharedPtr msg) {
  Ogre::Vector3 position;
  Ogre::Quaternion orientation;
  if (!context_->getFrameManager()->getTransform(
          msg->header.frame_id, msg->header.stamp, position, orientation)) {
    return;
  }

  scene_node_->setPosition(position);
  scene_node_->setOrientation(orientation);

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

    Ogre::ManualObject* obj = nullptr;
    auto it = block_objects_.find(key);
    if (it != block_objects_.end()) {
      obj = it->second;
      obj->clear();
    } else {
      obj = scene_manager_->createManualObject();
      obj->setDynamic(true);
      scene_node_->attachObject(obj);
      block_objects_.emplace(key, obj);
    }

    obj->begin("BaseWhiteNoLighting", Ogre::RenderOperation::OT_TRIANGLE_LIST);
    const size_t nverts = block.vertices.size();
    const bool has_normals = (block.normals.size() == nverts);
    const bool has_colors = (block.colors.size() == nverts);
    for (int32_t idx : block.triangles) {
      if (idx < 0 || static_cast<size_t>(idx) >= nverts) continue;
      const auto& v = block.vertices[static_cast<size_t>(idx)];
      obj->position(v.x, v.y, v.z);
      if (has_normals) {
        const auto& n = block.normals[static_cast<size_t>(idx)];
        obj->normal(n.x, n.y, n.z);
      }
      if (has_colors) {
        const auto& c = block.colors[static_cast<size_t>(idx)];
        obj->colour(c.r, c.g, c.b, c.a);
      }
    }
    obj->end();
  }
}

}  // namespace qublox::rviz

PLUGINLIB_EXPORT_CLASS(qublox::rviz::QubloxMeshDisplay, rviz_common::Display)
