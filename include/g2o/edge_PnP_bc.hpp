#ifndef ST_EDGE_PnP_BC_HPP
#define ST_EDGE_PnP_BC_HPP

#include <g2o/core/base_unary_edge.h>
#include <g2o/types/slam3d/edge_se3.h>
#include <g2o/types/slam3d/vertex_se3.h>
#include <g2o/types/slam3d/vertex_pointxyz.h>
#include <g2o/types/slam3d/parameter_camera.h>
#include <g2o/parameter_point_xyz.hpp>

namespace g2o {
// pinhole projection model
// m = point observation in board frame
// v[0] = board2camera
// error = proj(camera_matrix, board2camera * point) - measurement
class EdgePnP_BC : public g2o::BaseUnaryEdge<6, Eigen::Isometry3d, g2o::VertexSE3> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    EdgePnP_BC() : g2o::BaseUnaryEdge<6, Eigen::Isometry3d, g2o::VertexSE3>()
    {}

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
        const g2o::VertexSE3* v_board2camera = dynamic_cast<const g2o::VertexSE3*>(_vertices[0]);
        Eigen::Isometry3d board2camera = v_board2camera->estimate();
        
        _error = g2o::internal::toVectorMQT(_measurement.inverse() * board2camera);
    }
};

}


#endif
