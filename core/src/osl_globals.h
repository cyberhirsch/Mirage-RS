#pragma once

// OSL's ShaderGlobals as the code OSL generates for OptiX reads it (OSL 1.15,
// include/OSL/shaderglobals.h). Only P (sensor position) and N (lens sample) are
// used by camera shaders; the rest is zero.

namespace tlx {

struct OslVec3 {
    float x, y, z;
};

struct OslShaderGlobals {
    OslVec3 P, dPdx, dPdy;
    OslVec3 dPdz;
    OslVec3 I, dIdx, dIdy;
    OslVec3 N;
    OslVec3 Ng;
    float u, dudx, dudy;
    float v, dvdx, dvdy;
    OslVec3 dPdu, dPdv;
    float time;
    float dtime;
    OslVec3 dPdtime;
    OslVec3 Ps, dPsdx, dPsdy;
    void* renderstate;
    void* tracedata;
    void* objdata;
    void* context;
    void* shadingStateUniform;
    int thread_index;
    int shade_index;
    void* renderer;
    void* object2common;
    void* shader2common;
    void* Ci;
    float surfacearea;
    int raytype;
    int flipHandedness;
    int backfacing;
};

}  // namespace tlx
