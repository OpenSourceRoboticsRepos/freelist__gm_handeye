#ifndef ST_EDGE_CHAINED_PROJECTION_HPP
#define ST_EDGE_CHAINED_PROJECTION_HPP

#include <g2o/core/base_binary_edge.h>
#include <g2o/types/slam3d/edge_se3.h>
#include <g2o/types/slam3d/vertex_se3.h>
#include <g2o/parameter_point_xyz.hpp>

#include <opencv2/opencv.hpp>
#include "utils.h"

namespace g2o {
// pinhole projection model
// m = point observation in board frame
// p[0] = point param
// v[0] = board2camera
// v[1] = cameraiINcameraj
// error = proj(camera_matrix, cameraiINcameraj * board2camera * point) - measurement
class EdgeChainedProjection : public g2o::BaseBinaryEdge<2, Eigen::Vector2d, g2o::VertexSE3, g2o::VertexSE3> 
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    EdgeChainedProjection() :
        g2o::BaseBinaryEdge<2, Eigen::Vector2d, g2o::VertexSE3, g2o::VertexSE3>()
    {
        resizeParameters(1);
        installParameter(ptparam, 0);
        PinholeCameraModel camera_mod;
        installPinholemodel(camera_mod);
    }

    EdgeChainedProjection(PinholeCameraModel camera_mod) :
        g2o::BaseBinaryEdge<2, Eigen::Vector2d, g2o::VertexSE3, g2o::VertexSE3>()
    {
        resizeParameters(1);
        installParameter(ptparam, 0);
        installPinholemodel(camera_mod);
    }

    virtual bool read(std::istream &is) override 
    {
        Eigen::Vector2d v;
        is >> v(0) >> v(1);
        _measurement = v;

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
        Eigen::Vector2d v = _measurement;
        os << v(0) << " " << v(1);
        for (int i = 0; i < information().rows(); ++i)
            for (int j = i; j < information().cols(); ++j)
                os << " " << information()(i, j);
        return os.good();
    }

    virtual void computeError() override 
    {
        const g2o::VertexSE3* v_boardINcamera = dynamic_cast<const g2o::VertexSE3*>(_vertices[0]);
        const g2o::VertexSE3* v_c1INc2 = dynamic_cast<const g2o::VertexSE3*>(_vertices[1]);
        Eigen::Isometry3d boardINcamera = v_boardINcamera->estimate();
        Eigen::Isometry3d c1INc2 = v_c1INc2->estimate();
        Eigen::Isometry3d tot_transf = c1INc2 * boardINcamera;  
        
        auto transf = cv::Mat_<float>(4,4);
        isometry2cvmat(tot_transf, &transf);
        
        cv::Mat total_transf_r_vec, total_transf_t_vec;
        tfutils::transfMat2Exp<float>(transf, total_transf_r_vec, total_transf_t_vec);

        std::vector<cv::Point2f> pt_rpj;
        cv::Point3f pt(ptparam->point()[0], ptparam->point()[1], ptparam->point()[2]);
        projectPoints(cv::Mat(pt), total_transf_r_vec, total_transf_t_vec, 
                      _camera_mod.cameraMatrix(), 
                      _camera_mod.distorsionCoeff(), pt_rpj);

        Eigen::Vector2d uv(pt_rpj[0].x, pt_rpj[0].y);

        _error = _measurement - uv;
    }

private:
    g2o::ParameterPointXYZ* ptparam;
    PinholeCameraModel _camera_mod;

    void installPinholemodel(PinholeCameraModel camera_mod) 
    { 
        _camera_mod = camera_mod;
        return;
    }
    
};

}


#endif
