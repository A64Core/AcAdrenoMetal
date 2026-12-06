/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#import "metal/AcAdrenoMetalInternal.h"

// ============================================================================
// AcAdrenoMetalComputePipelineState
// ============================================================================

@implementation AcAdrenoMetalComputePipelineState {
  AcAdrenoMetalDevice                        *_device;
  std::shared_ptr<AcAdreno::AcCompiledShader> _compiledShader;
}

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
                    descriptor:(MTLComputePipelineDescriptor *)descriptor
                         error:(NSError **)error
{
  if ((device == nil) || (descriptor == nil) || (descriptor.computeFunction == nil)) {
    if (error != nullptr) {
      *error = AcAdreno::AcMakeMetalError (1, "Compute pipeline descriptor requires a computeFunction");
    }
    return nil;
  }

  self = [super initWithDevice:device pipelineStateDescriptor:descriptor];
  if (self == nil) {
    return nil;
  }
  _device = device;

  AcAdreno::AcCompileOptions Opts;
  Opts.AirOptions.VariableWorkgroupSize = true;
  MTLLinkedFunctions *LinkedFns =
    [descriptor respondsToSelector:@selector (linkedFunctions)] ? descriptor.linkedFunctions : nil;
  std::string Err;
  if (![device compileFunction:descriptor.computeFunction
               linkedFunctions:LinkedFns
                       options:Opts
                     outShader:&_compiledShader
                      outError:&Err]) {
    if (error != nullptr) {
      *error = AcAdreno::AcMakeMetalError (2, "Compute shader compilation failed: " + Err);
    }
    return nil;
  }

  return self;
}

- (std::shared_ptr<AcAdreno::AcCompiledShader>)compiledShader
{
  return _compiledShader;
}

- (NSUInteger)maxTotalThreadsPerThreadgroup
{
  return 256u;
}

- (NSUInteger)threadExecutionWidth
{
  return (_compiledShader && _compiledShader->DoubleThreadsize) ? 128u : 64u;
}

- (NSUInteger)staticThreadgroupMemoryLength
{
  return _compiledShader ? static_cast<NSUInteger> (_compiledShader->SharedMemBytes) : 0u;
}

- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
{
  (void)function;
  return nil;
}

- (id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name
{
  (void)name;
  return nil;
}

- (id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id)function
{
  (void)function;
  return nil;
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithAdditionalBinaryFunctions:
                                 (NSArray<id<MTLFunction>> *)functions
                                                                              error:(NSError **)error
{
  if ((functions == nil) || (functions.count == 0u)) {
    return self;
  }
  if (error != nullptr) {
    *error = AcAdreno::AcMakeMetalError (4, "Additional binary functions are not supported");
  }
  return nil;
}

- (id<MTLComputePipelineState>)
  newComputePipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>> *)functions
                                       resourceIndices:(NSArray<NSNumber *> *)resourceIndices
                                                 error:(NSError **)error
{
  (void)resourceIndices;
  return [self newComputePipelineStateWithAdditionalBinaryFunctions:functions error:error];
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithBinaryFunctions:(NSArray *)functions error:(NSError **)error
{
  return [self newComputePipelineStateWithAdditionalBinaryFunctions:functions error:error];
}

- (id)functionReflectionWithFunctionDescriptor:(id)descriptor
{
  (void)descriptor;
  return nil;
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (_device, self, anInvocation);
}

@end

// ============================================================================
// AcAdrenoMetalRenderPipelineState
// ============================================================================

namespace {

// Converts MTLColorWriteMask (R=8, G=4, B=2, A=1) to Adreno RB_MRT_CONTROL_COMPONENT_ENABLE (R=1, G=2, B=4, A=8).
uint8_t
AcColorWriteMaskFromMtl (MTLColorWriteMask Mask)
{
  uint8_t Out = 0u;
  if ((Mask & MTLColorWriteMaskRed) != 0u) {
    Out |= 0x1u;
  }
  if ((Mask & MTLColorWriteMaskGreen) != 0u) {
    Out |= 0x2u;
  }
  if ((Mask & MTLColorWriteMaskBlue) != 0u) {
    Out |= 0x4u;
  }
  if ((Mask & MTLColorWriteMaskAlpha) != 0u) {
    Out |= 0x8u;
  }
  return Out;
}

} // namespace

@implementation AcAdrenoMetalRenderPipelineState {
  AcAdrenoMetalDevice                        *_device;
  std::shared_ptr<AcAdreno::AcCompiledShader> _vertexShader;
  std::shared_ptr<AcAdreno::AcCompiledShader> _fragmentShader;
  BOOL                                        _blendEnable;
  uint8_t                                     _writeMask;
  MTLPixelFormat                              _color0PixelFormat;
  AcAdreno::AcBlendAttachmentDesc             _blendAttachments[4];
  std::vector<AcAdreno::AcVertexAttrDesc>     _vertexAttrs;
  std::vector<AcAdreno::AcVertexLayoutDesc>   _vertexLayouts;
}

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
                    descriptor:(MTLRenderPipelineDescriptor *)descriptor
                         error:(NSError **)error
{
  if ((device == nil) || (descriptor == nil) || (descriptor.vertexFunction == nil)) {
    if (error != nullptr) {
      *error = AcAdreno::AcMakeMetalError (1, "Render pipeline descriptor requires a vertexFunction");
    }
    return nil;
  }

  self = [super initWithDevice:device pipelineStateDescriptor:descriptor];
  if (self == nil) {
    return nil;
  }
  _device = device;

  AcAdreno::AcCompileOptions VsOpts;
  MTLLinkedFunctions        *VsLinked =
    [descriptor respondsToSelector:@selector (vertexLinkedFunctions)] ? descriptor.vertexLinkedFunctions : nil;
  std::string Err;
  if (![device compileFunction:descriptor.vertexFunction
               linkedFunctions:VsLinked
                       options:VsOpts
                     outShader:&_vertexShader
                      outError:&Err]) {
    if (error != nullptr) {
      *error = AcAdreno::AcMakeMetalError (2, "Vertex shader compilation failed: " + Err);
    }
    return nil;
  }

  if (descriptor.fragmentFunction != nil) {
    AcAdreno::AcCompileOptions FsOpts;
    FsOpts.AirOptions.ExternalVaryingSlots = &_vertexShader->Bindings.VaryingSlots;
    MTLLinkedFunctions *FsLinked =
      [descriptor respondsToSelector:@selector (fragmentLinkedFunctions)] ? descriptor.fragmentLinkedFunctions : nil;
    if (![device compileFunction:descriptor.fragmentFunction
                 linkedFunctions:FsLinked
                         options:FsOpts
                       outShader:&_fragmentShader
                        outError:&Err]) {
      if (error != nullptr) {
        *error = AcAdreno::AcMakeMetalError (3, "Fragment shader compilation failed: " + Err);
      }
      return nil;
    }
    for (const auto &In : _fragmentShader->Bindings.Inputs) {
      if ((In.Kind == AcAdreno::AcBindingKind::RenderTargetInput) && (In.LocationIndex > 0u)) {
        [device logGapOnce:"pso.fbfetch.mrt" detail:_fragmentShader->Bindings.EntryName.c_str ()];
        break;
      }
    }
  } else {
    // A6xx hardware requires a valid fragment shader base even for depth/stencil-only draws.
    _fragmentShader = [device emptyFragmentShader];
  }

  for (uint32_t rt = 0; rt < 4u; ++rt) {
    MTLRenderPipelineColorAttachmentDescriptor *Att = descriptor.colorAttachments[rt];
    AcAdreno::AcBlendAttachmentDesc             Desc;
    if (Att != nil) {
      Desc.Enable    = Att.blendingEnabled ? true : false;
      Desc.RgbSrc    = AcAdreno::AcBlendFactorFromMtl (Att.sourceRGBBlendFactor);
      Desc.RgbDst    = AcAdreno::AcBlendFactorFromMtl (Att.destinationRGBBlendFactor);
      Desc.RgbOp     = AcAdreno::AcBlendOpFromMtl (Att.rgbBlendOperation);
      Desc.AlphaSrc  = AcAdreno::AcBlendFactorFromMtl (Att.sourceAlphaBlendFactor);
      Desc.AlphaDst  = AcAdreno::AcBlendFactorFromMtl (Att.destinationAlphaBlendFactor);
      Desc.AlphaOp   = AcAdreno::AcBlendOpFromMtl (Att.alphaBlendOperation);
      Desc.WriteMask = AcColorWriteMaskFromMtl (Att.writeMask);
      if (Desc.Enable) {
        auto IsSrc1 = [] (MTLBlendFactor F) {
          return (F == MTLBlendFactorSource1Color) || (F == MTLBlendFactorOneMinusSource1Color) ||
                 (F == MTLBlendFactorSource1Alpha) || (F == MTLBlendFactorOneMinusSource1Alpha);
        };
        if (IsSrc1 (Att.sourceRGBBlendFactor) || IsSrc1 (Att.destinationRGBBlendFactor) ||
            IsSrc1 (Att.sourceAlphaBlendFactor) || IsSrc1 (Att.destinationAlphaBlendFactor)) {
          [device logGapOnce:"pso.dualSrcBlend" detail:""];
        }
      }
    }
    _blendAttachments[rt] = Desc;
  }

  for (uint32_t rt = 4u; rt < 8u; ++rt) {
    MTLRenderPipelineColorAttachmentDescriptor *Att = descriptor.colorAttachments[rt];
    if ((Att != nil) && (Att.pixelFormat != MTLPixelFormatInvalid)) {
      char Detail[32];
      std::snprintf (Detail, sizeof (Detail), "rt=%u", rt);
      [device logGapOnce:"pso.mrtGt4" detail:Detail];
      break;
    }
  }
  if ((descriptor.rasterSampleCount > 1u) && (descriptor.rasterSampleCount != 2u) &&
      (descriptor.rasterSampleCount != 4u)) {
    char Detail[32];
    std::snprintf (Detail, sizeof (Detail), "samples=%lu", static_cast<unsigned long> (descriptor.rasterSampleCount));
    [device logGapOnce:"pso.msaa" detail:Detail];
  }
  if (descriptor.alphaToCoverageEnabled || descriptor.alphaToOneEnabled) {
    [device logGapOnce:"pso.alphaToCov" detail:""];
  }

  MTLRenderPipelineColorAttachmentDescriptor *Att0 = descriptor.colorAttachments[0];
  _blendEnable                                     = (Att0 != nil) ? Att0.blendingEnabled : NO;
  _writeMask                                       = (Att0 != nil) ? AcColorWriteMaskFromMtl (Att0.writeMask) : 0xFu;
  _color0PixelFormat                               = (Att0 != nil) ? Att0.pixelFormat : MTLPixelFormatBGRA8Unorm;

  MTLVertexDescriptor *Vd = descriptor.vertexDescriptor;
  if (Vd != nil) {
    for (uint32_t i = 0; i < 31u; ++i) {
      MTLVertexAttributeDescriptor *Attr = Vd.attributes[i];
      if ((Attr != nil) && (Attr.format != MTLVertexFormatInvalid)) {
        AcAdreno::AcVertexFormat Fmt = AcAdreno::AcVertexFormatFromMtl (Attr.format);
        if (Fmt != AcAdreno::AcVertexFormat::Invalid) {
          AcAdreno::AcVertexAttrDesc A;
          A.AttrIndex   = i;
          A.BufferIndex = static_cast<uint32_t> (Attr.bufferIndex);
          A.Offset      = static_cast<uint32_t> (Attr.offset);
          A.Format      = Fmt;
          _vertexAttrs.push_back (A);
        } else {
          char Key[32];
          std::snprintf (Key, sizeof (Key), "pso.vertFmt.%lu", static_cast<unsigned long> (Attr.format));
          [device logGapOnce:Key detail:""];
        }
      }
      MTLVertexBufferLayoutDescriptor *Layout = Vd.layouts[i];
      if ((Layout != nil) && (Layout.stride > 0u)) {
        if ((Layout.stepFunction != MTLVertexStepFunctionPerVertex) &&
            (Layout.stepFunction != MTLVertexStepFunctionPerInstance)) {
          char Key[32];
          std::snprintf (Key, sizeof (Key), "pso.stepFn.%lu", static_cast<unsigned long> (Layout.stepFunction));
          [device logGapOnce:Key detail:""];
        }
        AcAdreno::AcVertexLayoutDesc L;
        L.BufferIndex = i;
        L.Stride      = static_cast<uint32_t> (Layout.stride);
        L.Instanced   = (Layout.stepFunction == MTLVertexStepFunctionPerInstance);
        L.StepRate    = (Layout.stepRate > 0u) ? static_cast<uint32_t> (Layout.stepRate) : 1u;
        _vertexLayouts.push_back (L);
      }
    }
  }

  return self;
}

- (std::shared_ptr<AcAdreno::AcCompiledShader>)vertexShader
{
  return _vertexShader;
}

- (std::shared_ptr<AcAdreno::AcCompiledShader>)fragmentShader
{
  return _fragmentShader;
}

- (BOOL)blendEnable
{
  return _blendEnable;
}

- (uint8_t)writeMask
{
  return _writeMask;
}

- (MTLPixelFormat)color0PixelFormat
{
  return _color0PixelFormat;
}

- (const AcAdreno::AcBlendAttachmentDesc &)blendAttachmentAtIndex:(uint32_t)index
{
  return _blendAttachments[(index < 4u) ? index : 0u];
}

- (const std::vector<AcAdreno::AcVertexAttrDesc> &)vertexAttrs
{
  return _vertexAttrs;
}

- (const std::vector<AcAdreno::AcVertexLayoutDesc> &)vertexLayouts
{
  return _vertexLayouts;
}

- (id<MTLFunctionHandle>)vertexFunctionHandleWithFunction:(id<MTLFunction>)function
{
  (void)function;
  return nil;
}

- (id<MTLFunctionHandle>)fragmentFunctionHandleWithFunction:(id<MTLFunction>)function
{
  (void)function;
  return nil;
}

- (id<MTLFunctionHandle>)tileFunctionHandleWithFunction:(id<MTLFunction>)function
{
  (void)function;
  return nil;
}

- (id<MTLFunctionHandle>)objectFunctionHandleWithFunction:(id<MTLFunction>)function
{
  (void)function;
  return nil;
}

- (id<MTLFunctionHandle>)meshFunctionHandleWithFunction:(id<MTLFunction>)function
{
  (void)function;
  return nil;
}

- (id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name stage:(MTLRenderStages)stage
{
  (void)name;
  (void)stage;
  return nil;
}

- (id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id)function stage:(MTLRenderStages)stage
{
  (void)function;
  (void)stage;
  return nil;
}

- (id<MTLRenderPipelineState>)
  newRenderPipelineStateWithAdditionalBinaryFunctions:(NSArray *)vertexAdditionalBinaryFunctions
                    fragmentAdditionalBinaryFunctions:(NSArray *)fragmentAdditionalBinaryFunctions
                                                error:(NSError **)error
{
  if (((vertexAdditionalBinaryFunctions == nil) || (vertexAdditionalBinaryFunctions.count == 0u)) &&
      ((fragmentAdditionalBinaryFunctions == nil) || (fragmentAdditionalBinaryFunctions.count == 0u))) {
    return self;
  }
  if (error != nullptr) {
    *error = AcAdreno::AcMakeMetalError (4, "Additional binary functions are not supported");
  }
  return nil;
}

- (id<MTLRenderPipelineState>)newTileRenderPipelineStateWithAdditionalBinaryFunctions:(NSArray *)functions
                                                                                error:(NSError **)error
{
  if ((functions == nil) || (functions.count == 0u)) {
    return self;
  }
  if (error != nullptr) {
    *error = AcAdreno::AcMakeMetalError (4, "Additional tile binary functions are not supported");
  }
  return nil;
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithBinaryFunctions:(id)additionalBinaryFunctions
                                                                  error:(NSError **)error
{
  (void)additionalBinaryFunctions;
  if (error != nullptr) {
    *error = AcAdreno::AcMakeMetalError (4, "Additional binary functions are not supported");
  }
  return nil;
}

- (MTLRenderPipelineDescriptor *)newRenderPipelineDescriptorForSpecialization
{
  return nil;
}

- (id)functionReflectionWithFunctionDescriptor:(id)descriptor stage:(MTLRenderStages)stage
{
  (void)descriptor;
  (void)stage;
  return nil;
}

- (id)reflectionForFunctionDescriptor:(id)descriptor
{
  (void)descriptor;
  return nil;
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (_device, self, anInvocation);
}

@end
