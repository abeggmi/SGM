#define uint8_t uchar
#define uint32_t uint
#define uint16_t ushort

__kernel void add_buffers(
    global const uint8_t* in0,
    global const uint8_t* in1,
    global const uint8_t* in2,
    global const uint8_t* in3,
    global uint32_t* out
){

    const int gid = get_global_id(0);

    out[gid]=in0[gid]+in1[gid]+in2[gid]+in3[gid];
}

__kernel void add_buffers_8path(
    global const uint8_t* in0,
    global const uint8_t* in1,
    global const uint8_t* in2,
    global const uint8_t* in3,
    global const uint8_t* in4,
    global const uint8_t* in5,
    global const uint8_t* in6,
    global const uint8_t* in7,
    global uint32_t* out
){
    const int gid = get_global_id(0);

    out[gid]=(uint16_t)(in0[gid]+in1[gid]+in2[gid]+in3[gid])+(uint16_t)(in4[gid]+in5[gid]+in6[gid]+in7[gid]);
}