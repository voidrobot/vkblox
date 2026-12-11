#pragma once

#include <OgreManualObject.h>
#include <OgreSceneNode.h>
#include <qublox_msgs/msg/mesh.hpp>
#include <rviz_common/message_filter_display.hpp>

namespace qublox::rviz {

class QubloxMeshDisplay : public rviz_common::MessageFilterDisplay<qublox_msgs::msg::Mesh> {
  Q_OBJECT

 public:
  QubloxMeshDisplay() = default;
  ~QubloxMeshDisplay() override;

 protected:
  void onInitialize() override;
  void reset() override;
  void processMessage(qublox_msgs::msg::Mesh::ConstSharedPtr msg) override;

 private:
  Ogre::ManualObject* mesh_object_ = nullptr;
};

}  // namespace qublox::rviz
