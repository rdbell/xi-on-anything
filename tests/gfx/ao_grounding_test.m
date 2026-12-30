/*
 * Exercise the Metal horizon and receiver masks with known geometry.
 * clang -fobjc-arc -framework Foundation -framework Metal FILE
 */
#import <Metal/Metal.h>
#include <assert.h>

#include "../../runtime/portable/gfx/gfx_ao_msl.h"

static const char source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n" AO_GROUNDING_MSL
	"static float rise(float3 d, float3 n = float3(0,1,0)) {\n"
	"  return ao_rise(d, length(d), float3(0,1,0), n, 1.75);\n"
	"}\n"
	"kernel void check_ground(device float *r [[buffer(0)]]) {\n"
	"  r[0] = rise(float3(.1, .2, 0));\n"
	"  r[1] = rise(float3(.6, .6, 0));\n"
	"  r[2] = rise(float3(1.2, 1., 0));\n"
	"  r[3] = rise(float3(2., 2., 0));\n"
	"  r[4] = rise(float3(.2, 0, .1));\n"
	"  r[5] = rise(float3(.8, .6, 0), float3(-.6, .8, 0));\n"
	"  r[6] = rise(float3(.1, .6, -.4));\n"
	"  float4 box = float4(-2, -2, 2, 2);\n"
	"  float2 water = float2(5, 1);\n"
	"  r[7] = ao_dry(float3(0, 1, 0), box, water);\n"
	"  r[8] = ao_dry(float3(0, 2, 0), box, water);\n"
	"  r[9] = ao_dry(float3(4, 5, 0), box, water);\n"
	"  r[10] = ao_dry(float3(4, 2, 0), box, water);\n"
	"  r[11] = ao_ground(1, 1, 1, 10, -1);\n"
	"  r[12] = ao_ground(1, 1, 1, 40, -1);\n"
	"  r[13] = ao_ground(1, 1, 1, 10, 1);\n"
	"  r[14] = ao_ground(1, 0, 1, 10, -1);\n"
	"  r[15] = ao_ground(1, 1, 0, 10, -1);\n"
	"}\n";

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		NSError *err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:@(source)
						       options:nil
							 error:&err];
		id<MTLFunction> fn = [lib newFunctionWithName:@"check_ground"];
		id<MTLComputePipelineState> pipe =
			fn ? [dev newComputePipelineStateWithFunction:fn
								error:&err] :
			     nil;

		if (!pipe) {
			NSLog(@"Cannot build grounding test %@", err);
			return 1;
		}
		id<MTLBuffer> out = [dev
			newBufferWithLength:16 * sizeof(float)
				    options:MTLResourceStorageModeShared];
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		id<MTLCommandBuffer> cmd = [queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
		MTLSize one = MTLSizeMake(1, 1, 1);

		[enc setComputePipelineState:pipe];
		[enc setBuffer:out offset:0 atIndex:0];
		[enc dispatchThreads:one threadsPerThreadgroup:one];
		[enc endEncoding];
		[cmd commit];
		[cmd waitUntilCompleted];
		assert(cmd.status == MTLCommandBufferStatusCompleted);
		const float *r = out.contents;

		assert(r[0] > r[1] && r[1] > r[2] && r[2] > 0);
		for (int i = 3; i <= 9; i++)
			assert(r[i] == 0);
		assert(r[10] == 1);
		assert(r[11] > .4 && r[11] < 1);
		for (int i = 12; i <= 15; i++)
			assert(r[i] == 1);
		printf("Grounding passed. Horizon weights %.3f %.3f %.3f\n",
		       r[0], r[1], r[2]);
	}
	return 0;
}
