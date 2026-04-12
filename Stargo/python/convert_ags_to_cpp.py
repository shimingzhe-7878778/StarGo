#!/usr/bin/env python3
# MIT License
# 
# Copyright (c) 2026 GoAI Project
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.



import torch
import numpy as np
import sys
import os

def convert_ags_model(pth_path: str, bin_path: str):
    
    
    print(f"="*60)
    print(f"加载AGS模型: {pth_path}")
    print(f"="*60)
    

    try:
        checkpoint = torch.load(pth_path, map_location='cpu', weights_only=False)
    except Exception as e:
        print(f"✗ 错误: 无法加载模型 - {e}")
        return False
    

    board_size = checkpoint.get('board_size', 19)
    num_channels = checkpoint.get('num_channels', 128)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    
    print(f"\n模型信息:")
    print(f"  棋盘大小: {board_size}x{board_size}")
    print(f"  通道数: {num_channels}")
    print(f"  参数量: {len(state_dict)}")
    

    input_dim_expected = board_size * board_size * 3
    if 'shared_body.0.weight' in state_dict:
        actual_input_dim = state_dict['shared_body.0.weight'].shape[1]
        print(f"  实际输入维度: {actual_input_dim}")
        print(f"  期望输入维度: {input_dim_expected}")
        
        if actual_input_dim != input_dim_expected:
            print(f"\n⚠ 警告: 输入维度不匹配！")
            print(f"  模型使用 {actual_input_dim} 维输入")
            print(f"  C++期望 {input_dim_expected} 维输入")
            print(f"  差异: {input_dim_expected - actual_input_dim} 维")
            

            response = input("\n是否继续转换？(y/n): ").strip().lower()
            if response != 'y':
                print("取消转换")
                return False
    

    print(f"\n提取权重...")
    
    layers = {}
    

    if 'shared_body.0.weight' in state_dict and 'shared_body.0.bias' in state_dict:
        w = state_dict['shared_body.0.weight'].cpu().numpy()
        b = state_dict['shared_body.0.bias'].cpu().numpy()
        layers['inputLayer'] = (w, b)
        print(f"  ✓ inputLayer: {w.shape}")
    

    if 'shared_body.2.weight' in state_dict and 'shared_body.2.bias' in state_dict:
        w = state_dict['shared_body.2.weight'].cpu().numpy()
        b = state_dict['shared_body.2.bias'].cpu().numpy()
        layers['hiddenLayer1'] = (w, b)
        print(f"  ✓ hiddenLayer1: {w.shape}")
    

    if 'value_head.0.weight' in state_dict and 'value_head.0.bias' in state_dict:
        w = state_dict['value_head.0.weight'].cpu().numpy()
        b = state_dict['value_head.0.bias'].cpu().numpy()
        layers['valueHead'] = (w, b)
        print(f"  ✓ valueHead: {w.shape}")
    

    required_layers = ['inputLayer', 'hiddenLayer1', 'valueHead']
    missing = [l for l in required_layers if l not in layers]
    if missing:
        print(f"\n✗ 错误: 缺少必要的层: {missing}")
        return False
    



    print(f"\n  ⚠ 创建policyHead占位符（AGS模型无策略头）")
    policy_w = np.random.randn(361, 256).astype(np.float32) * 0.01
    policy_b = np.zeros(361, dtype=np.float32)
    layers['policyHead'] = (policy_w, policy_b)
    

    print(f"\n写入二进制文件: {bin_path}")
    total_floats = 0
    
    with open(bin_path, 'wb') as f:

        layer_order = ['inputLayer', 'hiddenLayer1', 'policyHead', 'valueHead']
        
        for layer_name in layer_order:
            if layer_name in layers:
                w, b = layers[layer_name]
                

                w_flat = w.flatten().astype(np.float32)
                f.write(w_flat.tobytes())
                total_floats += len(w_flat)
                print(f"  写入 {layer_name}.weights: {len(w_flat)} floats ({len(w_flat)*4/1024:.1f} KB)")
                

                b_flat = b.flatten().astype(np.float32)
                f.write(b_flat.tobytes())
                total_floats += len(b_flat)
                print(f"  写入 {layer_name}.biases: {len(b_flat)} floats ({len(b_flat)*4/1024:.1f} KB)")
    
    file_size_kb = os.path.getsize(bin_path) / 1024
    print(f"\n✓ 转换成功！")
    print(f"  总浮点数: {total_floats:,}")
    print(f"  文件大小: {file_size_kb:.1f} KB")
    print(f"  输出路径: {bin_path}")
    
    return True


def compare_models(model1_path: str, model2_path: str):
    
    print(f"\n{'='*60}")
    print(f"模型对比分析")
    print(f"{'='*60}")
    
    models = []
    for name, path in [("ags_latest", model1_path), ("best_ags_model", model2_path)]:
        try:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            sd = checkpoint['model_state_dict']
            

            total_params = sum(v.numel() for v in sd.values())
            param_sizes = {k: v.numel() for k, v in sd.items()}
            
            models.append({
                'name': name,
                'path': path,
                'params': total_params,
                'param_sizes': param_sizes,
                'checkpoint': checkpoint
            })
            
            print(f"\n{name}:")
            print(f"  总参数量: {total_params:,}")
            print(f"  文件大小: {os.path.getsize(path)/1024:.1f} KB")
            
        except Exception as e:
            print(f"\n{name}: 加载失败 - {e}")
    
    if len(models) == 2:
        print(f"\n{'='*60}")
        print(f"建议:")
        print(f"  根据文件名，'best_ags_model'应该是性能更好的模型")
        print(f"  建议使用: best_ags_model.pth")
        print(f"{'='*60}")


def main():
    if len(sys.argv) < 2:
        print("用法: python convert_ags_to_cpp.py <pth文件路径> [输出bin路径]")
        print("\n示例:")
        print("  python convert_ags_to_cpp.py ags_latest.pth")
        print("  python convert_ags_to_cpp.py best_ags_model.pth ags_best.bin")
        print("\n特殊命令:")
        print("  python convert_ags_to_cpp.py --compare
        sys.exit(1)
    

    if sys.argv[1] == '--compare':
        model1 = '/media/shimingzhe/Stargo/Stargo/models/ags/ags_latest.pth'
        model2 = '/media/shimingzhe/Stargo/Stargo/models/ags/best_ags_model.pth'
        compare_models(model1, model2)
        return
    
    pth_path = sys.argv[1]
    
    if not os.path.exists(pth_path):
        print(f"✗ 错误: 文件不存在 - {pth_path}")
        sys.exit(1)
    

    if len(sys.argv) >= 3:
        bin_path = sys.argv[2]
    else:
        bin_path = pth_path.replace('.pth', '.bin')
    

    os.makedirs(os.path.dirname(os.path.abspath(bin_path)), exist_ok=True)
    

    success = convert_ags_model(pth_path, bin_path)
    
    if success:
        print(f"\n✓ 完成！C++ AGS评估器现在可以加载: {bin_path}")
        print(f"\n在C++代码中使用:")
        print(f'  engine->loadNeuralNetwork("{bin_path}");')
    else:
        print(f"\n✗ 转换失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
