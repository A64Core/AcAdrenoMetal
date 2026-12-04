/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#import "metal/AcAdrenoMetalInternal.h"

// ============================================================================
// AcAdrenoMetalComputePipelineState
// ============================================================================

@implementation AcAdrenoMetalComputePipelineState {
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

  AcAdreno::AcCompileOptions Opts;
  Opts.AirOptions.VariableWorkgroupSize = true;
  std::string Err;
  if (![device compileFunction:descriptor.computeFunction options:Opts outShader:&_compiledShader outError:&Err]) {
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
  return 1024u;
}

- (NSUInteger)threadExecutionWidth
{
  return (_compiledShader && _compiledShader->DoubleThreadsize) ? 128u : 64u;
}

- (NSUInteger)staticThreadgroupMemoryLength
{
  return _compiledShader ? static_cast<NSUInteger> (_compiledShader->SharedMemBytes) : 0u;
}

@end

// ============================================================================
// AcAdrenoMetalRenderPipelineState
// ============================================================================

@implementation AcAdrenoMetalRenderPipelineState {
  std::shared_ptr<AcAdreno::AcCompiledShader> _vertexShader;
  std::shared_ptr<AcAdreno::AcCompiledShader> _fragmentShader;
  BOOL                                        _blendEnable;
  uint8_t                                     _writeMask;
  MTLPixelFormat                              _color0PixelFormat;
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

  AcAdreno::AcCompileOptions VsOpts;
  std::string                Err;
  if (![device compileFunction:descriptor.vertexFunction options:VsOpts outShader:&_vertexShader outError:&Err]) {
    if (error != nullptr) {
      *error = AcAdreno::AcMakeMetalError (2, "Vertex shader compilation failed: " + Err);
    }
    return nil;
  }

  if (descriptor.fragmentFunction != nil) {
    AcAdreno::AcCompileOptions FsOpts;
    FsOpts.AirOptions.ExternalVaryingSlots = &_vertexShader->Bindings.VaryingSlots;
    if (![device compileFunction:descriptor.fragmentFunction options:FsOpts outShader:&_fragmentShader outError:&Err]) {
      if (error != nullptr) {
        *error = AcAdreno::AcMakeMetalError (3, "Fragment shader compilation failed: " + Err);
      }
      return nil;
    }
  }

  MTLRenderPipelineColorAttachmentDescriptor *Att0 = descriptor.colorAttachments[0];
  _blendEnable                                     = (Att0 != nil) ? Att0.blendingEnabled : NO;
  _writeMask         = (Att0 != nil) ? static_cast<uint8_t> (Att0.writeMask & 0xFu) : 0xFu;
  _color0PixelFormat = (Att0 != nil) ? Att0.pixelFormat : MTLPixelFormatBGRA8Unorm;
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

@end
