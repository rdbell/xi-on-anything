/*
 * Compare the Metal sky reduction to a double-precision hemisphere integral.
 * Optional arguments name folders of raw RGBA16Float faces, face0 to face5.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>

#include "../../runtime/portable/gfx/gfx_cloud_msl.h"
#include "../../runtime/portable/gfx/gfx_skylight.h"

static id<MTLDevice> device;
static id<MTLComputePipelineState> pipeline;
static id<MTLCommandQueue> queue;

static void reference(double sum[4][4], unsigned int face, int size,
		      const __fp16 *pixels)
{
	for (int y = 0; y < size; y++) {
		for (int x = 0; x < size; x++) {
			double u = (2 * x + 1.) / size - 1;
			double v = 1 - (2 * y + 1.) / size;
			double r = sqrt(1 + u * u + v * v);
			double h = (face == 2 ? 1 : face == 3 ? -1 : v) / r;
			double w[] = { h, sqrt(1 - h * h), h < .04, h > .96 };
			const __fp16 *p = pixels + (y * size + x) * 4;

			if (h <= 0)
				continue;
			for (int k = 0; k < 4; k++) {
				double a = w[k] / (r * r * r);

				for (int c = 0; c < 3; c++)
					sum[k][c] += a * pow(p[c], 2.2);
				sum[k][3] += a;
			}
		}
	}
}

/* A flat channel must match the original unclouded dome. */
static void check_flat(const struct sky_light *light)
{
	struct sky_vertex dome[180] = { 0 };
	struct sky_light clear;

	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 2; j++) {
			float h = (i + j) / 3.0f;
			struct sky_vertex *v = &dome[60 * i + j];

			v->z = sqrtf(1 - h * h) * 52428;
			v->y = -h * 52428;
			v->color = 128;
		}
	}
	assert(sky_integrate(&clear, (const uint8_t *)dome, 60));
	assert(fabsf(light->top[2] - clear.top[2]) < .0001f);
	assert(fabsf(light->side[2] - clear.side[2]) < .0001f);
}

static NSData *face_pixels(NSString *folder, int i, int n)
{
	if (folder) {
		NSString *name = [NSString stringWithFormat:@"face%d", i];
		NSString *path = [folder stringByAppendingPathComponent:name];

		return [NSData dataWithContentsOfFile:path];
	}
	NSMutableData *face = [NSMutableData dataWithLength:n * n * 8];
	__fp16 *p = face.mutableBytes;

	for (int j = 0; j < n * n; j++) {
		p[4 * j] = i == 3 ? 10 : (i + 1) * .2;
		p[4 * j + 1] = (j / n + .5) / n;
		p[4 * j + 2] = 128.f / 255;
		p[4 * j + 3] = j & 1;
	}
	return face;
}

static void check_faces(NSString *folder, int n)
{
	double sum[4][4] = { 0 };
	MTLTextureDescriptor *desc = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
					     width:n
					    height:n
					 mipmapped:NO];

	desc.textureType = MTLTextureType2DArray;
	desc.arrayLength = 6;
	desc.storageMode = MTLStorageModeShared;
	id<MTLTexture> sky = [device newTextureWithDescriptor:desc];

	for (int i = 0; i < 6; i++) {
		NSData *data = face_pixels(folder, i, n);

		assert(data.length == (NSUInteger)n * n * 8);
		reference(sum, i, n, data.bytes);
		[sky replaceRegion:MTLRegionMake2D(0, 0, n, n)
			  mipmapLevel:0
				slice:i
			    withBytes:data.bytes
			  bytesPerRow:n * 8
			bytesPerImage:data.length];
	}
	id<MTLBuffer> out = [device
		newBufferWithLength:sizeof(struct sky_light)
			    options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> cmd = [queue commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

	[enc setComputePipelineState:pipeline];
	[enc setTexture:sky atIndex:0];
	[enc setBuffer:out offset:0 atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
		threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
	[enc endEncoding];
	[cmd commit];
	[cmd waitUntilCompleted];
	assert(cmd.status == MTLCommandBufferStatusCompleted);
	const struct sky_light *s = out.contents;
	const float *rows[] = { s->top, s->side, s->horizon, s->zenith };
	double error = 0;

	for (int i = 0; i < 4; i++) {
		assert(rows[i][3] == (i == 0));
		for (int j = 0; j < 3; j++) {
			double expected = sum[i][j] / sum[i][3];

			assert(isfinite(rows[i][j]));
			error = fmax(error, fabs(rows[i][j] - expected));
		}
	}
	printf("%s (%d px) max error %.8g\n",
	       folder ? folder.UTF8String : "Synthetic sky", n, error);
	assert(error < 1e-5);
	if (!folder)
		check_flat(s);
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		device = MTLCreateSystemDefaultDevice();
		queue = [device newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> lib = [device newLibraryWithSource:@(CLOUD_MSL)
							  options:nil
							    error:&error];
		id<MTLFunction> kernel =
			[lib newFunctionWithName:@"cloud_reduce"];

		if (kernel)
			pipeline = [device
				newComputePipelineStateWithFunction:kernel
							      error:&error];
		if (!pipeline) {
			NSLog(@"Cannot build cloud reduction %@", error);
			return 1;
		}
		check_faces(nil, 64);
		for (int i = 1; i < argc; i++) {
			NSString *path = @(argv[i]);
			NSString *first =
				[path stringByAppendingPathComponent:@"face0"];
			NSData *file = [NSData dataWithContentsOfFile:first];
			int n = sqrt(file.length / 8);

			assert(n >= 32 && n <= 1024);
			check_faces(path, n);
		}
	}
	return 0;
}
