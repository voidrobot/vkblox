#include "qublox_rviz_plugin/qublox_mesh_display.hpp"

#include <OgreMaterialManager.h>
#include <OgreSceneManager.h>
#include <OgreTechnique.h>
#include <pluginlib/class_list_macros.hpp>

#include <algorithm>
#include <atomic>

namespace qublox::rviz {

namespace {
std::atomic<uint64_t> g_material_counter{0};
}  // namespace

QubloxMeshDisplay::QubloxMeshDisplay() {
  cut_ceiling_property_ = new rviz_common::properties::BoolProperty(
      "Cut Ceiling", true,
      "Hide triangles above Ceiling Height so indoor scenes remain visible from above.",
      this, SLOT(updateCeilingOptions()));
  ceiling_height_property_ = new rviz_common::properties::FloatProperty(
      "Ceiling Height", 2.5f,
      "Maximum Z height (m) of rendered triangles when Cut Ceiling is enabled.",
      this, SLOT(updateCeilingOptions()));
}

QubloxMeshDisplay::~QubloxMeshDisplay() {
  clear_all_blocks();
  if (material_) {
    Ogre::MaterialManager::getSingleton().remove(material_->getName());
    material_.reset();
  }
}

void QubloxMeshDisplay::ensure_material() {
  if (material_) {
    return;
  }
  const uint64_t id = g_material_counter.fetch_add(1u);
  material_name_ = "QubloxMeshDoubleSidedMat_" + std::to_string(id);
  material_ = Ogre::MaterialManager::getSingleton().create(
      material_name_, Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME);
  material_->setReceiveShadows(false);
  Ogre::Technique* tech = material_->getTechnique(0);
  if (tech != nullptr && tech->getNumPasses() > 0) {
    Ogre::Pass* pass = tech->getPass(0);
    pass->setLightingEnabled(false);
    pass->setCullingMode(Ogre::CULL_NONE);
    pass->setVertexColourTracking(Ogre::TVC_DIFFUSE);
    pass->setDepthCheckEnabled(true);
    pass->setDepthWriteEnabled(true);
  }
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
  block_cache_.clear();
}

void QubloxMeshDisplay::onInitialize() {
  MFDClass::onInitialize();
  ensure_material();
}

void QubloxMeshDisplay::reset() {
  MFDClass::reset();
  clear_all_blocks();
}

void QubloxMeshDisplay::updateCeilingOptions() {
  for (const auto& kv : block_cache_) {
    rebuild_block_object(kv.first, kv.second);
  }
}

void QubloxMeshDisplay::rebuild_block_object(
    const BlockKey& key, const qublox_msgs::msg::MeshBlock& block) {
  ensure_material();
  const bool cut_ceiling = cut_ceiling_property_ ? cut_ceiling_property_->getBool() : true;
  const float ceiling_z = ceiling_height_property_ ? ceiling_height_property_->getFloat() : 2.5f;

  const size_t nverts = block.vertices.size();
  const size_t ntris = block.triangles.size() / 3u;
  const bool has_normals = (block.normals.size() == nverts);
  const bool has_colors = (block.colors.size() == nverts);

  bool any_emitted = false;
  for (size_t t = 0; t < ntris; ++t) {
    const int32_t i0 = block.triangles[t * 3u + 0u];
    const int32_t i1 = block.triangles[t * 3u + 1u];
    const int32_t i2 = block.triangles[t * 3u + 2u];
    if (i0 < 0 || i1 < 0 || i2 < 0 ||
        static_cast<size_t>(i0) >= nverts ||
        static_cast<size_t>(i1) >= nverts ||
        static_cast<size_t>(i2) >= nverts) {
      continue;
    }
    if (cut_ceiling &&
        (block.vertices[static_cast<size_t>(i0)].z > ceiling_z ||
         block.vertices[static_cast<size_t>(i1)].z > ceiling_z ||
         block.vertices[static_cast<size_t>(i2)].z > ceiling_z)) {
      continue;
    }
    any_emitted = true;
    break;
  }

  if (!any_emitted) {
    auto it = block_objects_.find(key);
    if (it != block_objects_.end()) {
      if (it->second != nullptr) {
        scene_manager_->destroyManualObject(it->second);
      }
      block_objects_.erase(it);
    }
    return;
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

  obj->begin(material_name_, Ogre::RenderOperation::OT_TRIANGLE_LIST);
  for (size_t t = 0; t < ntris; ++t) {
    const int32_t idxs[3] = {
        block.triangles[t * 3u + 0u],
        block.triangles[t * 3u + 1u],
        block.triangles[t * 3u + 2u],
    };
    if (idxs[0] < 0 || idxs[1] < 0 || idxs[2] < 0 ||
        static_cast<size_t>(idxs[0]) >= nverts ||
        static_cast<size_t>(idxs[1]) >= nverts ||
        static_cast<size_t>(idxs[2]) >= nverts) {
      continue;
    }
    if (cut_ceiling &&
        (block.vertices[static_cast<size_t>(idxs[0])].z > ceiling_z ||
         block.vertices[static_cast<size_t>(idxs[1])].z > ceiling_z ||
         block.vertices[static_cast<size_t>(idxs[2])].z > ceiling_z)) {
      continue;
    }
    for (int k = 0; k < 3; ++k) {
      const size_t vi = static_cast<size_t>(idxs[k]);
      const auto& v = block.vertices[vi];
      obj->position(v.x, v.y, v.z);
      if (has_normals) {
        const auto& n = block.normals[vi];
        obj->normal(n.x, n.y, n.z);
      }
      if (has_colors) {
        const auto& c = block.colors[vi];
        obj->colour(c.r, c.g, c.b, c.a);
      }
    }
  }
  obj->end();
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
      block_cache_.erase(key);
      auto it = block_objects_.find(key);
      if (it != block_objects_.end()) {
        if (it->second != nullptr) {
          scene_manager_->destroyManualObject(it->second);
        }
        block_objects_.erase(it);
      }
      continue;
    }

    block_cache_[key] = block;
    rebuild_block_object(key, block);
  }
}

}  // namespace qublox::rviz

PLUGINLIB_EXPORT_CLASS(qublox::rviz::QubloxMeshDisplay, rviz_common::Display)
