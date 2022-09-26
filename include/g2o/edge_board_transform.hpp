#ifndef ST_HANDEYE_EDGE_BoardToBoard_TRANSFORM_HPP
#define ST_HANDEYE_EDGE_BoardToBoard_TRANSFORM_HPP

#include <g2o/core/base_multi_edge.h>
#include <g2o/types/slam3d/edge_se3.h>
#include <g2o/types/slam3d/vertex_se3.h>


namespace g2o {
// estimate object2eye transformation
// m = Hand1ToHand2 in the world
// v[0] = boardINcamera_from
// v[1] = boardINcamera_to
// v[2] = boardINhand
typedef Eigen::Matrix<double,6,1> Vector6d;
    
class EdgeBoardToBoardTransform : public g2o::BaseMultiEdge<6, Eigen::Isometry3d> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    EdgeBoardToBoardTransform() : g2o::BaseMultiEdge<6, Eigen::Isometry3d>()
    {
        resize(3);
    }

    // Same code as before
    virtual bool read(std::istream &is) override 
    {
        Vector6d v;
        is >> v(0) >> v(1) >> v(2) >> v(3) >> v(4) >> v(5);
        _measurement = g2o::internal::fromVectorMQT(v);

        for (int i = 0; i < information().rows(); ++i)
            for (int j = i; j < information().cols(); ++j) {
                is >> information()(i, j);
                    if (i != j)
                        information()(j, i) = information()(i, j);
        }
        return true;
    }

    virtual bool write(std::ostream &os) const override 
    {
        Vector6d v = g2o::internal::toVectorMQT(_measurement);
        os << v(0) << " " << v(1) << " " << v(2) << " " << v(3) << " " << v(4) << " " << v(5) << " ";
        for (int i = 0; i < information().rows(); ++i)
            for (int j = i; j < information().cols(); ++j)
                os << " " << information()(i, j);
        return os.good();
    }

    // New error formulation
    virtual void computeError() override 
    {
        const g2o::VertexSE3* vfrom_boardINcamera = dynamic_cast<const g2o::VertexSE3*>(_vertices[0]);
        const g2o::VertexSE3* vto_boardINcamera = dynamic_cast<const g2o::VertexSE3*>(_vertices[1]);
        const g2o::VertexSE3* v_boardINhand = dynamic_cast<const g2o::VertexSE3*>(_vertices[2]);

        Eigen::Isometry3d tfrom_boardINcamera = vfrom_boardINcamera->estimate();
        Eigen::Isometry3d tto_boardINcamera = vto_boardINcamera->estimate();
        Eigen::Isometry3d t_boardINhand = v_boardINhand->estimate();

        Eigen::Isometry3d delta_boardINcamera = tfrom_boardINcamera.inverse() * tto_boardINcamera;
        Eigen::Isometry3d delta = t_boardINhand.inverse() *_measurement * 
                                  t_boardINhand * delta_boardINcamera.inverse();
        _error = g2o::internal::toVectorMQT(delta);
    }

    // It returns the estimated transform from hand_pos1 to hand_pos2
    Eigen::Isometry3d estimated_world2deltahand() const {
        const g2o::VertexSE3* vfrom_boardINcamera = dynamic_cast<const g2o::VertexSE3*>(_vertices[0]);
        const g2o::VertexSE3* vto_boardINcamera = dynamic_cast<const g2o::VertexSE3*>(_vertices[1]);
        const g2o::VertexSE3* v_boardINhand = dynamic_cast<const g2o::VertexSE3*>(_vertices[2]);

        Eigen::Isometry3d tfrom_boardINcamera = vfrom_boardINcamera->estimate();
        Eigen::Isometry3d tto_boardINcamera = vto_boardINcamera->estimate();
        Eigen::Isometry3d t_boardINhand = v_boardINhand->estimate();

        Eigen::Isometry3d delta_boardINcamera = tfrom_boardINcamera.inverse() * tto_boardINcamera;
        return t_boardINhand * delta_boardINcamera * t_boardINhand.inverse();
        
    }
};
}


#endif
