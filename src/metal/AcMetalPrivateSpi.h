/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

// Private Metal.framework base classes and SPI declarations resolved dynamically from
// Metal.framework at bundle load time.

@interface _MTLObjectWithLabel : NSObject

@property (copy, atomic) NSString *label;
@end

@interface MTLTargetDeviceArchitecture : NSObject

@property (readwrite, nonatomic) uint32_t cpuType;
@property (readwrite, nonatomic) uint32_t subType;
@property (readwrite, nonatomic) uint32_t driverVersion;
@end

@interface _MTLDevice : NSObject
- (instancetype)init;
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
- (void)initLimits;
- (void)initFeatureQueries;
- (void)initGPUFamilySupport;
- (void)initWorkarounds;
- (NSUInteger)featureProfile;
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily;
- (BOOL)supportsSampleCount:(NSUInteger)sampleCount;
- (id)_deviceWrapper;
- (void)_setDeviceWrapper:(id)wrapper;
- (NSUInteger)deviceLinearTextureAlignmentBytes;
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes;
- (NSUInteger)linearTextureAlignmentBytes;
- (NSUInteger)iosurfaceTextureAlignmentBytes;
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes;
- (NSString *)vendorName;
- (NSString *)familyName;
- (NSString *)productName;
- (MTLTargetDeviceArchitecture *)targetDeviceArchitecture;
@end

@interface _MTLCommandQueue : _MTLObjectWithLabel
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTLCommandQueueDescriptor *)descriptor;
- (void)submitCommandBuffers:(const id __unsafe_unretained *)buffers count:(NSUInteger)count;
- (void)commandBufferDidComplete:(id<MTLCommandBuffer>)commandBuffer
                       startTime:(uint64_t)startTime
                  completionTime:(uint64_t)completionTime
                           error:(NSError *)error;
- (dispatch_queue_t)completionQueue;
@end

@interface _MTLCommandBuffer : _MTLObjectWithLabel
- (instancetype)initWithQueue:(id<MTLCommandQueue>)queue
           retainedReferences:(BOOL)retainedReferences
         synchronousDebugMode:(BOOL)synchronousDebugMode;
- (void)didScheduleWithStartTime:(uint64_t)startTime endTime:(uint64_t)endTime error:(NSError *)error;
- (void)didCompleteWithStartTime:(uint64_t)startTime endTime:(uint64_t)endTime error:(NSError *)error;
- (void)setCurrentCommandEncoder:(id<MTLCommandEncoder>)encoder;
@end

@interface _MTLCommandEncoder : _MTLObjectWithLabel
- (instancetype)initWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
- (void)endEncoding;
- (NSUInteger)getType;
- (uint64_t)getDriverUniqueID;
@end

@interface _MTLResource : _MTLObjectWithLabel
- (instancetype)init;
@end

@interface _MTLRenderPipelineState : NSObject <MTLRenderPipelineState>
- (instancetype)initWithDevice:(id<MTLDevice>)device pipelineStateDescriptor:(MTLRenderPipelineDescriptor *)descriptor;
@end

@interface _MTLComputePipelineState : NSObject <MTLComputePipelineState>
- (instancetype)initWithDevice:(id<MTLDevice>)device pipelineStateDescriptor:(MTLComputePipelineDescriptor *)descriptor;
@end

@interface _MTLSamplerState : NSObject <MTLSamplerState>
- (instancetype)initWithDevice:(id<MTLDevice>)device samplerDescriptor:(MTLSamplerDescriptor *)descriptor;
@end

@interface _MTLDepthStencilState : NSObject <MTLDepthStencilState>
- (instancetype)initWithDevice:(id<MTLDevice>)device depthStencilDescriptor:(MTLDepthStencilDescriptor *)descriptor;
@end

@interface _MTLFence : _MTLObjectWithLabel
@end

@interface _MTLFunction : NSObject

@property (readonly) NSString       *name;
@property (readonly) MTLFunctionType functionType;
- (dispatch_data_t)bitcodeData;
- (dispatch_data_t)reflectionData;
@end

@interface MTLRenderPipelineReflection (AcMetalReflectionSPI)
- (instancetype)initWithVertexData:(dispatch_data_t)vertexData
                      fragmentData:(dispatch_data_t)fragmentData
        serializedVertexDescriptor:(dispatch_data_t)serializedVertexDescriptor
                            device:(id<MTLDevice>)device
                           options:(MTLPipelineOption)options
                             flags:(uint64_t)flags;
@end

@interface MTLComputePipelineReflection (AcMetalReflectionSPI)
- (instancetype)initWithSerializedData:(dispatch_data_t)serializedData
                                device:(id<MTLDevice>)device
                               options:(MTLPipelineOption)options
                                 flags:(uint64_t)flags;
@end

static inline void
AcAttachRuntimeProtocol (Class Cls, const char *ProtoName)
{
  Protocol *Proto = objc_getProtocol (ProtoName);
  if (Proto != nil) {
    class_addProtocol (Cls, Proto);
  }
}
