/*
 * The world precedes the clouds in XI. Composite their four strips over
 * the dome at the end of the scene and use that light on the next frame.
 * The cube faces share one pass. No pixels come back to the CPU.
 */
#include "gfx_cloud_msl.h"

#define CLOUD_SIZE 64
#define CLOUD_INTERVAL 8

static const char CLOUD_DRAW_MSL[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct Layer { float4x4 model, uv; float4 factor, eyeZ, fog; };\n"
	"struct Out { float4 p [[position]]; uint face [[render_target_array_index]];\n"
	"  float4 color; float2 uv; float fog; };\n"
	"vertex Out cloud_vs(uint id [[vertex_id]], uint instance [[instance_id]],\n"
	"    device const uint* v [[buffer(0)]], constant Layer& u [[buffer(1)]]) {\n"
	"  Out o;\n"
	"  bool dome = u.factor.a < 0.;\n"
	"  uint k = id * (dome ? 4 : 9);\n"
	"  float3 p = as_type<float3>(uint3(v[k], v[k+1], v[k+2]));\n"
	"  o.color = float4(as_type<uchar4>(v[k+(dome ? 3 : 6)]).bgra) / 255.;\n"
	"  o.uv = 0.;\n"
	"  o.fog = dot(float4(p,1.), u.eyeZ);\n"
	"  if (!dome) {\n"
	"    float2 uv = as_type<float2>(uint2(v[k+7],v[k+8]));\n"
	"    o.uv = (u.uv * float4(uv,1,1)).xy;\n"
	"    p = (u.model * float4(p,1)).xyz;\n"
	"  }\n"
	"  o.face = instance < 3 ? instance : instance + 1;\n"
	"  float3 q = o.face == 0 ? float3(-p.z,-p.y, p.x) :\n"
	"             o.face == 1 ? float3( p.z,-p.y,-p.x) :\n"
	"             o.face == 2 ? float3( p.x, p.z,-p.y) :\n"
	"             o.face == 4 ? float3( p.x,-p.y, p.z) :\n"
	"                           float3(-p.x,-p.y,-p.z);\n"
	"  o.p = float4(q.xy, q.z*.5, q.z);\n"
	"  return o;\n"
	"}\n"
	"fragment float4 cloud_fs(Out i [[stage_in]], texture2d<float> t [[texture(0)]],\n"
	"    constant Layer& u [[buffer(1)]]) {\n"
	"  if (u.factor.a < 0.) return float4(i.color.rgb,1);\n"
	"  constexpr sampler s(filter::linear, address::repeat);\n"
	"  float4 a = t.sample(s,i.uv) * u.factor;\n"
	"  a.a *= 2.;\n"
	"  a = saturate(saturate(a) * i.color * 4.);\n"
	"  a.rgb = mix(a.rgb, u.fog.rgb, saturate(abs(i.fog)));\n"
	"  return a;\n"
	"}\n";

struct cloud_layer {
	float model[16], uv[16], factor[4], eye_z[4], fog[4];
};

struct cloud_strip {
	struct cloud_layer layer;
	id<MTLTexture> texture;
	id<MTLBuffer> buffer;
	NSUInteger offset;
	uint32_t vertices;
};

static struct {
	id<MTLRenderPipelineState> draw;
	id<MTLComputePipelineState> reduce;
	id<MTLTexture> faces;
	id<MTLBuffer> result;
	struct cloud_strip strips[4];
	struct sky_light base;
	float forward[3];
	GfxTex *target;
	uint64_t seen, updated, collecting, world, bound;
	unsigned int count, zone;
	int weather, refresh, tried;
	int harbor, reflection_only;
} g_cloud;

static void cloud_clear(void)
{
	for (int i = 0; i < 4; i++) {
		[g_cloud.strips[i].texture release];
		g_cloud.strips[i].texture = nil;
	}
	g_cloud.count = 0;
	g_cloud.harbor = 0;
}

static void cloud_shutdown(void)
{
	cloud_clear();
	[g_cloud.draw release];
	[g_cloud.reduce release];
	[g_cloud.faces release];
	[g_cloud.result release];
	memset(&g_cloud, 0, sizeof(g_cloud));
}

static int cloud_init(void)
{
	if (g_cloud.tried)
		return g_cloud.result != nil;
	g_cloud.tried = 1;
	NSError *err = nil;
	id<MTLLibrary> lib = compile(CLOUD_MSL);
	id<MTLFunction> fn = [lib newFunctionWithName:@"cloud_reduce"];

	if (fn)
		g_cloud.reduce = [g_dev
			newComputePipelineStateWithFunction:fn
						      error:&err];
	[fn release];
	[lib release];
	if (!g_cloud.reduce ||
	    g_cloud.reduce.maxTotalThreadsPerThreadgroup < 256) {
		fprintf(stderr, "Cloud reduction unavailable\n");
		return 0;
	}
	lib = compile(CLOUD_DRAW_MSL);
	if (!lib)
		return 0;
	MTLRenderPipelineDescriptor *pd =
		[[MTLRenderPipelineDescriptor alloc] init];
	id<MTLFunction> vs = [lib newFunctionWithName:@"cloud_vs"];
	id<MTLFunction> fs = [lib newFunctionWithName:@"cloud_fs"];
	MTLRenderPipelineColorAttachmentDescriptor *a = pd.colorAttachments[0];

	pd.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
	pd.vertexFunction = vs;
	pd.fragmentFunction = fs;
	a.pixelFormat = MTLPixelFormatRGBA16Float;
	a.blendingEnabled = YES;
	a.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
	a.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	g_cloud.draw =
		[g_dev newRenderPipelineStateWithDescriptor:pd error:&err];
	[vs release];
	[fs release];
	[pd release];
	[lib release];
	if (!g_cloud.draw) {
		fprintf(stderr, "Cloud pipeline failed %s\n",
			err ? err.localizedDescription.UTF8String : "?");
		return 0;
	}
	MTLTextureDescriptor *desc = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
					     width:CLOUD_SIZE
					    height:CLOUD_SIZE
					 mipmapped:NO];

	desc.textureType = MTLTextureType2DArray;
	desc.arrayLength = 6;
	desc.storageMode = MTLStorageModePrivate;
	desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	g_cloud.faces = [g_dev newTextureWithDescriptor:desc];
	if (g_cloud.faces)
		g_cloud.result = [g_dev
			newBufferWithLength:sizeof(struct sky_light)
				    options:MTLResourceStorageModePrivate];
	return g_cloud.result != nil;
}

static int cloud_valid(void)
{
	if (!g_cloud.seen || g_cloud.seen + 1 != g_serial ||
	    g_cloud.target != g_rt || g_cloud.zone != g_pbr.zone ||
	    g_cloud.weather != g_weather)
		return 0;
	for (int i = 0; i < 3; i++)
		if (fabsf(g_cloud.base.horizon[i] - g_pbr.dome.horizon[i]) >
		    .04f)
			return 0;
	return 1;
}

/* The two harbors draw the same overcast layers in opposite orders. */
static int cloud_placement(const GfxDraw *d)
{
	unsigned int n = g_cloud.collecting == g_serial ? g_cloud.count : 0;
	int centered = !d->u.wv[12] && !d->u.wv[13] && !d->u.wv[14];
	int selbina = g_pbr.zone == 248;
	int dunes = g_pbr.valkurm && g_pbr.zone == 103;
	int low = dunes && g_weather == 2;
	float offset = low ? 20.f : (selbina || dunes) ? 40.f : 10.f;

	if (centered && !d->fs.fog)
		return 1;
	if (!g_pbr.ocean || g_fxs.water <= 0 || !d->tex[0] ||
	    (!selbina && !dunes && g_pbr.zone != 249))
		return 0;
	uint64_t hash = d->tex[0]->pbr_hash;

	if (dunes) {
		uint64_t sheet = low ? 0xcec70f783c9c514aull :
				       0xc867591fb2137730ull;

		if (n < 2 || hash != sheet)
			return 0;
	} else if (g_weather == 2 && hash == 0xcec70f783c9c514aull) {
		/* The centered layer has linear fog starting at the eye. */
		if ((n < 2) == selbina)
			return centered && d->fs.fog == 3 &&
			       d->u.params[2] == 0 && d->u.params[3] > 0;
	} else if (!selbina || n < 2 || hash != 0x6445f47a1bf4693eull) {
		return 0;
	}
	if (low) {
		if (d->fs.fog != 3 || d->u.params[2] || !(d->u.params[3] > 0))
			return 0;
	} else if (d->fs.fog) {
		return 0;
	}
	for (int i = 0; i < 3; i++) {
		float y = offset * g_pbr.frame.view[4 + i];

		if (!(fabsf(d->u.wv[12 + i] - y) < .0001f))
			return 0;
	}
	return 1;
}

/* Match both texture stages. Other transparent strips include sky effects. */
static int cloud_shape(const GfxDraw *d)
{
	const GfxStage *a = &d->fs.st[0], *b = &d->fs.st[1];

	return d->prim == GFX_TRIANGLESTRIP && !d->vertex_start &&
	       !d->indices && !d->ibuf && !d->u.vofs && !d->vs.prog &&
	       !d->vs.rhw && !d->vs.lighting && !d->fs.prog &&
	       cloud_placement(d) && d->pipe.src == 5 && d->pipe.dst == 6 &&
	       d->pipe.op == 1 && !d->depth.zwrite && d->cull == 1 &&
	       d->fs.nstages == 2 && d->tex[0] && d->tex[0] != g_rt &&
	       a->tex == 1 && a->cop == 4 && a->aop == 5 && a->ca1 == 2 &&
	       a->aa1 == 2 && a->ca2 == 3 && a->aa2 == 3 && !b->tex &&
	       b->cop == 6 && b->aop == 6 && b->ca1 == 1 && b->aa1 == 1 &&
	       !b->ca2 && !b->aa2 && d->vs.ttf[0] == 2 && !d->vs.tci[0] &&
	       d->u.stride[0] == 36 &&
	       pbr_element(d, GFX_R_POSITION, GFX_FLOAT3, 0) &&
	       pbr_element(d, GFX_R_DIFFUSE, GFX_D3DCOLOR, 24) &&
	       pbr_element(d, GFX_R_TEXCOORD0, GFX_FLOAT2, 28);
}

/* Eye-space fog needs a fresh cube after a turn of four degrees. */
static int cloud_turned(void)
{
	if (!g_cloud.reflection_only || g_weather != 2)
		return 0;
	float dot = 0;

	for (int i = 0; i < 3; i++)
		dot += g_cloud.forward[i] * g_pbr.frame.view[4 * i + 2];
	return dot < .99756f;
}

static void cloud_note(const GfxDraw *d)
{
	if (!g_pbr.clouds || g_cloud.world != g_serial || !g_pbr.sky_count ||
	    !pbr_have_sky() || !g_pbr.have_view || !cloud_shape(d))
		return;
	if (g_cloud.collecting != g_serial) {
		cloud_clear();
		g_cloud.collecting = g_serial;
		g_cloud.refresh = !cloud_valid() || cloud_turned() ||
				  g_cloud.updated + CLOUD_INTERVAL <= g_serial;
	}
	/* Each cloud layer has a crown followed by a horizon strip. */
	unsigned int i = g_cloud.count++;

	int low = g_pbr.valkurm && g_pbr.ocean && g_pbr.zone == 103 &&
		  g_weather == 2;
	unsigned int count = low ? (i % 2 ? 989 : 176) : (i % 2 ? 973 : 209);

	if (i >= 4 || d->count != count) {
		g_cloud.count = 5;
		return;
	}
	if (d->fs.fog || d->u.wv[12] || d->u.wv[13] || d->u.wv[14])
		g_cloud.harbor = 1;
	if (!g_cloud.refresh)
		return;
	struct cloud_strip *s = &g_cloud.strips[i];
	size_t bytes = (d->count + 2) * 36;
	const void *v = pbr_stream(d, 0, bytes);

	if (!v || !d->tex[0]->view) {
		g_cloud.count = 5;
		return;
	}
	s->texture = [d->tex[0]->view retain];
	s->vertices = d->count + 2;
	memcpy(ring(bytes, 16, &s->buffer, &s->offset), v, bytes);
	float wv[16];

	memcpy(wv, d->u.wv, sizeof(wv));
	wv[15] = 0;
	gfx_mat_mul(s->layer.model, wv, g_pbr.iv);
	memcpy(s->layer.uv, d->u.texm[0], sizeof(s->layer.uv));
	memcpy(s->layer.factor, d->u.tfactor, sizeof(s->layer.factor));
	if (d->fs.fog) {
		memcpy(s->layer.fog, d->u.fogcolor, sizeof(s->layer.fog));
		for (int j = 0; j < 4; j++)
			s->layer.eye_z[j] = wv[4 * j + 2] / d->u.params[3];
	} else {
		memset(s->layer.eye_z, 0, sizeof(s->layer.eye_z));
		memset(s->layer.fog, 0, sizeof(s->layer.fog));
	}
}

static int cloud_reduce(void)
{
	id<MTLComputeCommandEncoder> c = compute_enc(GFX_PASS_OTHER);

	if (!c)
		return 0;
	[c setComputePipelineState:g_cloud.reduce];
	[c setTexture:g_cloud.faces atIndex:0];
	[c setBuffer:g_cloud.result offset:0 atIndex:0];
	[c dispatchThreadgroups:MTLSizeMake(1, 1, 1)
		threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
	[c endEncoding];
	return 1;
}

static int cloud_render(void)
{
	if (!cloud_init())
		return 0;
	flush_pass();
	MTLRenderPassDescriptor *rp =
		[MTLRenderPassDescriptor renderPassDescriptor];

	rp.renderTargetArrayLength = 6;
	rp.colorAttachments[0].texture = g_cloud.faces;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> e = render_enc(cmd(), rp);
	struct cloud_layer dome = { .factor = { 0, 0, 0, -1 } };
	id<MTLBuffer> vb;
	NSUInteger off;
	size_t size = g_pbr.sky_count * sizeof(struct sky_vertex);

	if (!e)
		return 0;
	memcpy(ring(size, 16, &vb, &off), g_pbr.sky_mesh, size);
	[e setRenderPipelineState:g_cloud.draw];
	[e setVertexBuffer:vb offset:off atIndex:0];
	[e setVertexBytes:&dome length:sizeof(dome) atIndex:1];
	[e setFragmentBytes:&dome length:sizeof(dome) atIndex:1];
	[e setFragmentTexture:g_pbr.white atIndex:0];
	[e drawPrimitives:MTLPrimitiveTypeTriangle
		  vertexStart:0
		  vertexCount:g_pbr.sky_count
		instanceCount:5];
	for (int i = 0; i < 4; i++) {
		struct cloud_strip *s = &g_cloud.strips[i];

		[e setVertexBuffer:s->buffer offset:s->offset atIndex:0];
		[e setVertexBytes:&s->layer length:sizeof(s->layer) atIndex:1];
		[e setFragmentBytes:&s->layer
			     length:sizeof(s->layer)
			    atIndex:1];
		[e setFragmentTexture:s->texture atIndex:0];
		[e drawPrimitives:MTLPrimitiveTypeTriangleStrip
			  vertexStart:0
			  vertexCount:s->vertices
			instanceCount:5];
	}
	[e endEncoding];
	if (!g_cloud.harbor && !cloud_reduce())
		return 0;
	g_cloud.base = g_pbr.dome;
	g_cloud.reflection_only = g_cloud.harbor;
	for (int i = 0; i < 3; i++)
		g_cloud.forward[i] = g_pbr.frame.view[4 * i + 2];
	g_cloud.updated = g_serial;
	g_cloud.zone = g_pbr.zone;
	g_cloud.weather = g_weather;
	g_cloud.target = g_pbr.sky_target;
	return 1;
}

static void cloud_finish(GfxTex *color)
{
	/* A sun visibility query can leave a different target bound. */
	if (g_cloud.collecting != g_serial || color != g_pbr.sky_target)
		return;
	@autoreleasepool {
		int same = g_cloud.reflection_only == g_cloud.harbor;

		if (g_cloud.count == 4 &&
		    (g_cloud.refresh ? cloud_render() : same))
			g_cloud.seen = g_serial;
		cloud_clear();
	}
}

static void cloud_bind(void)
{
	g_cloud.world = g_serial;
	/* A harbor reflection must not relight the town. */
	if (g_pbr.clouds && pbr_have_sky() && cloud_valid() &&
	    !g_cloud.reflection_only) {
		g_cloud.bound = g_serial;
		[g_enc setFragmentBuffer:g_cloud.result offset:0 atIndex:17];
		return;
	}
	struct sky_light sky = pbr_have_sky() ? g_pbr.dome :
						(struct sky_light){ 0 };

	[g_enc setFragmentBytes:&sky length:sizeof(sky) atIndex:17];
}
