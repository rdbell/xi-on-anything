/*
 * Draw the water mirror over a synthetic plane and check what it keeps.
 * clang -fobjc-arc -framework Foundation -framework Metal FILE
 */
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../../runtime/portable/gfx/gfx_water_msl.h"

static const char PLANE_MSL[] =
	"struct Surface { float4 pos [[position]]; float alpha; };\n"
	"vertex Surface plane_vs(uint id [[vertex_id]],\n"
	"    constant Reflection& u [[buffer(0)]],\n"
	"    constant float& alpha [[buffer(1)]]) {\n"
	"    float3 p = float3(id & 1 ? 90. : -90., 0., id & 2 ? -90. : -1.);\n"
	"    return {u.proj * (u.view * float4(p, 1.)), alpha};\n"
	"}\n";

#include "../../runtime/portable/gfx/gfx_mirror_msl.h"

enum { SIZE = 64, PIXELS = SIZE * SIZE };

struct uniform {
	float iv[16], view[16], proj[16], settings[4], offset[4];
	float sun[4], light[4];
};

struct sample {
	float height, alpha, tint, foam;
	int known; /* tell the shader about the tint */
	float overlay, spray;
};

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLRenderPipelineState> pipe_state;

static void check(int ok, const char *what)
{
	if (ok)
		return;
	fprintf(stderr, "Failed: %s\n", what);
	exit(1);
}

static id<MTLTexture> texture(MTLPixelFormat format, int layers, float value)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:format
					     width:SIZE
					    height:SIZE
					 mipmapped:NO];
	int parts = format == MTLPixelFormatDepth32Float ? 1 : 4;
	static float data[PIXELS * 4];

	if (layers > 1) {
		d.textureType = MTLTextureType2DArray;
		d.arrayLength = layers;
	}
	d.storageMode = MTLStorageModeShared;
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];

	for (int i = 0; i < PIXELS * parts; i++)
		data[i] = value;
	/* The upper half is open sky. */
	for (int i = 0; parts == 1 && i < PIXELS / 2; i++)
		data[i] = 1;
	for (int i = 0; i < layers; i++)
		[t replaceRegion:MTLRegionMake2D(0, 0, SIZE, SIZE)
			  mipmapLevel:0
				slice:i
			    withBytes:data
			  bytesPerRow:SIZE * parts * sizeof(float)
			bytesPerImage:0];
	return t;
}

/* World Y points down, so a negative height is above the water. */
static void draw(struct sample s, float *out)
{
	float n = .1f, f = 1000;
	struct uniform u = {
		.iv = { 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, s.height, 0,
			1 },
		.view = { 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, s.height, 0,
			  1 },
		.proj = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, f / (n - f), -1, 0, 0,
			  n * f / (n - f), 0 },
		.settings = { 1, 0, 0, 1 },
	};
	float t = s.known ? s.tint : 0;
	float tint[8] = { t, t,		t,	s.known ? 1 / s.alpha : 0,
			  1, s.overlay, s.spray };
	id<MTLTexture> frame =
		texture(MTLPixelFormatRGBA32Float, 1, .2f + s.tint + s.foam);
	MTLRenderPassDescriptor *rp =
		[MTLRenderPassDescriptor renderPassDescriptor];

	rp.colorAttachments[0].texture = frame;
	rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLRenderCommandEncoder> e =
		[cb renderCommandEncoderWithDescriptor:rp];

	[e setRenderPipelineState:pipe_state];
	[e setVertexBytes:&u length:sizeof(u) atIndex:0];
	[e setVertexBytes:&s.alpha length:sizeof(s.alpha) atIndex:1];
	[e setFragmentBytes:&u length:sizeof(u) atIndex:5];
	[e setFragmentBytes:tint length:sizeof(tint) atIndex:6];
	[e setFragmentTexture:texture(MTLPixelFormatRGBA32Float, 1, .2f)
		      atIndex:8];
	[e setFragmentTexture:texture(MTLPixelFormatDepth32Float, 1, .9999f)
		      atIndex:9];
	[e setFragmentTexture:texture(MTLPixelFormatRGBA32Float, 6, .6f)
		      atIndex:10];
	[e drawPrimitives:MTLPrimitiveTypeTriangleStrip
		vertexStart:0
		vertexCount:4];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	check(cb.status == MTLCommandBufferStatusCompleted, "draw");
	[frame getBytes:out
		bytesPerRow:SIZE * 4 * sizeof(float)
		 fromRegion:MTLRegionMake2D(0, 0, SIZE, SIZE)
		mipmapLevel:0];
}

/* The largest distance from an expected difference between two draws. */
static float apart(const float *a, const float *b, float expected)
{
	float worst = 0;

	for (int i = 0; i < PIXELS * 4; i++)
		if (i % 4 != 3)
			worst = fmaxf(worst, fabsf(a[i] - b[i] - expected));
	return worst;
}

int main(void)
{
	static float plain[PIXELS * 4], other[PIXELS * 4], flat[PIXELS * 4];

	@autoreleasepool {
		dev = MTLCreateSystemDefaultDevice();
		if (![dev supportsFamily:MTLGPUFamilyApple1]) {
			puts("Skipped: needs an Apple GPU");
			return 0;
		}
		queue = [dev newCommandQueue];
		NSString *source = [NSString
			stringWithFormat:@"#include <metal_stdlib>\n"
					  "using namespace metal;\n%s%s%s",
					 REFLECTION_MSL, PLANE_MSL, MIRROR_MSL];
		NSError *err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:source
						       options:nil
							 error:&err];

		check(lib != nil, err.localizedDescription.UTF8String);
		MTLRenderPipelineDescriptor *pd =
			[[MTLRenderPipelineDescriptor alloc] init];

		pd.vertexFunction = [lib newFunctionWithName:@"plane_vs"];
		pd.fragmentFunction = [lib newFunctionWithName:@"mirror_fs"];
		pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
		pipe_state = [dev newRenderPipelineStateWithDescriptor:pd
								 error:&err];
		check(pipe_state != nil, err.localizedDescription.UTF8String);

		for (int i = 0; i < PIXELS * 4; i++)
			flat[i] = .2f;
		draw((struct sample){ -2, .3f, 0, 0, 0 }, plain);
		/* The mirrored pixel is in the frame, but the clouds are not. */
		check(plain[4 * (48 * SIZE + 32)] > .22f, "sky has its clouds");
		draw((struct sample){ -2, .3f, 0, .3f, 0 }, other);
		check(apart(other, plain, .3f) < .001f, "foam stays on top");
		draw((struct sample){ -2, 0, 0, 0, 0 }, other);
		check(apart(other, flat, 0) < 1e-6f, "dry shore is unchanged");
		draw((struct sample){ 2, .3f, 0, 0, 0 }, other);
		check(apart(other, flat, 0) < 1e-6f, "no mirror from below");

		draw((struct sample){ -2, .3f, .1f, 0, 1 }, plain);
		draw((struct sample){ -2, .3f, .1f, 0, 0 }, other);
		check(apart(other, plain, 0) > .01f, "tint is not foam");
		draw((struct sample){ -2, .3f, .1f, .3f, 1 }, other);
		check(apart(other, plain, .3f) < .001f, "foam over the tint");

		struct sample pool = {
			.height = -2, .alpha = .3f, .overlay = .85f, .spray = 1
		};

		draw(pool, plain);
		check(apart(plain, flat, 0) > .005f, "pool reflects the sky");
		pool.foam = .3f;
		draw(pool, other);
		check(apart(other, flat, .3f) < 1e-6f,
		      "bright spray is intact");
		pool.foam = 0;
		pool.spray = 0;
		pool.alpha = 0;
		draw(pool, other);
		check(apart(other, flat, 0) < 1e-6f, "channel bank is dry");
		pool.alpha = .3f;
		pool.height = 2;
		draw(pool, other);
		check(apart(other, flat, 0) < 1e-6f, "channel from below");
	}
	puts("Water mirror checks passed");
	return 0;
}
