#ifndef ST_HANDEYE_EDGE_CHAINEQWCBCHB_TRANSFORM_HPP
#define ST_HANDEYE_EDGE_CHAINEQWCBCHB_TRANSFORM_HPP

#include <g2o/core/base_multi_edge.h>
#include <g2o/types/slam3d/edge_se3.h>
#include <g2o/types/slam3d/vertex_se3.h>


namespace g2o {
// estimate handINWorld transformation
// from chainEQ1
// m = handINworld
// v[0] = boardINhand
// v[1] = cameraINworld
// v[2] = boardIncamera
typedef Eigen::Matrix<double,6,1> Vector6d;
    
class EdgeChainEqWCBCHBTransform : public g2o::BaseMultiEdge<6, Eigen::Isometry3d> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    EdgeChainEqWCBCHBTransform() : g2o::BaseMultiEdge<6, Eigen::Isometry3d>()
    {
        resize(3);
    }

    virtual bool read(std::istream &is) override 
    {
        Vector6d v;
        is >> v(0) >> v(1) >> v(2) >> v(3) >> v(4) >> v(5);
        _measurement = g2o::internal::fromVectorMQT(v);

        for (int i = 0; i < information().rows(); ++i)
            for (int j = i; j < information().cols(); ++j) 
            {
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

    virtual void computeError() override 
    {
        const g2o::VertexSE3* v_boardINhand = dynamic_cast<const g2o::VertexSE3*>(_vertices[0]);
        const g2o::VertexSE3* v_cameraINworld = dynamic_cast<const g2o::VertexSE3*>(_vertices[1]);
        const g2o::VertexSE3* v_boardIncamera = dynamic_cast<const g2o::VertexSE3*>(_vertices[2]);

        Eigen::Isometry3d boardINhand = v_boardINhand->estimate();
        Eigen::Isometry3d cameraINworld = v_cameraINworld->estimate();
        Eigen::Isometry3d boardIncamera = v_boardIncamera->estimate();

        Eigen::Isometry3d handINworld = cameraINworld * boardIncamera * boardINhand.inverse();
        Eigen::Isometry3d delta = _measurement.inverse() * handINworld;
        _error = g2o::internal::toVectorMQT(delta);
    }

    // Hand in world reference frame
    Eigen::Isometry3d estimated_world2hand() const 
    {
        const g2o::VertexSE3* v_boardINhand = dynamic_cast<const g2o::VertexSE3*>(_vertices[0]);
        const g2o::VertexSE3* v_cameraINworld = dynamic_cast<const g2o::VertexSE3*>(_vertices[1]);
        const g2o::VertexSE3* v_boardIncamera = dynamic_cast<const g2o::VertexSE3*>(_vertices[2]);

        Eigen::Isometry3d boardINhand = v_boardINhand->estimate();
        Eigen::Isometry3d cameraINworld = v_cameraINworld->estimate();
        Eigen::Isometry3d boardIncamera = v_boardIncamera->estimate();

    
        Eigen::Isometry3d handINworld = cameraINworld * boardIncamera * boardINhand.inverse();
        
        return handINworld;
    }
};
}


#endif
