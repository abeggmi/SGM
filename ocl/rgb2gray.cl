#define uint32_t uint
#define uint8_t uchar

kernel void rgb2gray(
    global float *rgb_values,
    global uint8_t *gray_out,
    int numValues
){

    int idx = get_global_id(0);
    int idxVec3 = idx*3;
    float3 gMem;
    

    if (idx<numValues){
        gMem.x = rgb_values[idxVec3]; // red
        gMem.y = rgb_values[idxVec3+1]; // green
        gMem.z = rgb_values[idxVec3+2]; // blue
    }

    gray_out[idx]=(uint8_t)(0.2125*gMem.x + 0.7154*gMem.y + 0.0721*gMem.z);

}