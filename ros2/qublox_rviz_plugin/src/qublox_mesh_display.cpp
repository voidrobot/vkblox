#include "qublox_rviz_plugin/qublox_mesh_display.hpp"

#include <OgreSceneManager.h>
#include <pluginlib/class_list_macros.hpp>

namespace qublox::rviz {

QubloxMeshDisplay::~QubloxMeshDisplay() {
  if (mesh_object_ != nullptr && scene_manager_ != nullptr) {
    scene_manager_->destroyManualObject(mesh_object_);
    mesh_object_ = nullptr;
  }
}

void QubloxMeshDisplay::onInitialize() {
  MFDClass::onInitialize();
  mesh_object_ = scene_manager_->createManualObject();
  mesh_object_->setDynamic(true);
  scene_node_->attachObject(mesh_object_);
}

void QubloxMeshDisplay::reset() {
  MFDClass::reset();
  if (mesh_object_ != nullptr) {
    mesh_object_->clear();
  }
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

  if (mesh_object_ == nullptr) return;
  mesh_object_->clear();
  mesh_object_->begin("BaseWhiteNoLighting", Ogre::RenderOperation::OT_TRIANGLE_LIST);

  for (const auto& block : msg->blocks) {
    const size_t nverts = block.vertices.size();
    const bool has_normals = (block.normals.size() == nverts);
    const bool has_colors = (block.colors.size() == nverts);
    for (int32_t idx : block.triangles) {
      if (idx < 0 || static_cast<size_t>(idx) >= nverts) continue;
      const auto& v = block.vertices[static_cast<size_t>(idx)];
      mesh_object_->position(v.x, v.y, v.z);
      if (has_normals) {
        const auto& n = block.normals[static_cast<size_t>(idx)];
        mesh_object_->normal(n.x, n.y, n.z);
      }
      if (has_colors) {
        const auto& c = block.colors[static_cast<size_t>(idx)];
        mesh_object_->colour(c.r, c.g, c.b, c.a);
      }
    }
  }
  mesh_object_->end();
}

}  // namespace qublox::rviz

PLUGINLIB_EXPORT_CLASS(qublox::rviz::QubloxMeshDisplay, rviz_common::Display)
