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



import sys
sys.path.insert(0, '/media/shimingzhe/Stargo/Stargo/cpp/python')

from go_ai import GoBoard, GoEngine

def demo_basic_usage():
    
    print("="*70)
    print("1. 基础用法 - 棋盘操作")
    print("="*70)
    

    board = GoBoard()
    print(f"✓ 创建19x19棋盘")
    print(f"  当前玩家: {'黑方' if board.get_current_player() == 1 else '白方'}")
    print(f"  合法移动数: {len(board.get_legal_moves())}")
    

    board.play_move(9, 9, 1)
    board.play_move(16, 3, 2)
    print(f"\n✓ 进行两步对弈")
    print(f"  黑棋: (9, 9)")
    print(f"  白棋: (16, 3)")
    

    color = board.get_color(9, 9)
    print(f"\n✓ 位置(9,9)的棋子: {'黑棋' if color == 1 else '白棋' if color == 2 else '空'}")
    

    cloned = board.clone()
    print(f"✓ 克隆棋盘成功")


def demo_ags_evaluator():
    
    print("\n" + "="*70)
    print("2. AGS评估器 - 局面评分与风险评估")
    print("="*70)
    
    engine = GoEngine.create_with_inference()
    

    models = engine.list_models('nn')
    if not models:
        print("✗ 未找到可用的神经网络模型")
        return
    
    model_name = models[0]
    success = engine.load_neural_network(model_name)
    print(f"{'✓' if success else '✗'} 加载AGS模型: {model_name}")
    
    if not success:
        print("  提示: 请确保模型文件存在于 /models/ags_best.bin")
        return
    
    board = GoBoard()
    board.play_move(9, 9, 1)
    board.play_move(16, 3, 2)
    

    score = engine.evaluate_position(board)
    print(f"\n✓ 局面评估:")
    print(f"  黑方胜率: {score:.4f}")
    

    quick = engine.quick_score(board, 3, 3)
    print(f"\n✓ 快速评分 (3,3): {quick:.4f}")
    

    risk = engine.assess_risk(board, 3, 3)
    print(f"✓ 风险评估 (3,3): {risk:.4f}")
    

    alive = engine.check_life_death(board, 9, 9)
    print(f"✓ 死活检查 (9,9): {'存活' if alive else '死亡'}")
    

    pressure = engine.get_pressure_level(board)
    pressure_names = ['大优', '优势', '均势', '劣势', '大劣']
    print(f"✓ 压力等级: {pressure_names[pressure] if pressure < len(pressure_names) else '未知'}")
    

    phase = engine.detect_phase(board)
    phase_names = ['开局', '中盘', '攻杀', '收官']
    print(f"✓ 对局阶段: {phase_names[phase] if phase < len(phase_names) else '未知'}")


def demo_neural_network():
    
    print("\n" + "="*70)
    print("3. 神经网络 - 策略与价值预测")
    print("="*70)
    
    engine = GoEngine.create_with_inference()
    

    models = engine.list_models('nn')
    if not models:
        print("✗ 未找到可用的神经网络模型")
        return
    
    model_name = models[0]
    success = engine.load_neural_network(model_name)
    if not success:
        print(f"✗ 模型加载失败: {model_name}")
        return
    
    board = GoBoard()
    board.play_move(9, 9, 1)
    

    result = engine.nn_forward(board, top_k=5)
    if result:
        print(f"✓ 神经网络推理成功")
        print(f"  局面价值: {result['value']:.4f}")
        print(f"  Top-5推荐:")
        for i, (x, y, score) in enumerate(result['top_moves'], 1):
            print(f"    {i}. ({x}, {y}) - 得分: {score:.4f}")
        
        print(f"  策略分布点数: {len(result['policy'])}")
    

def demo_mcts():
    
    print("\n" + "="*70)
    print("4. MCTS引擎 - 蒙特卡洛树搜索")
    print("="*70)
    
    engine = GoEngine.create_with_inference()
    
    board = GoBoard()
    board.play_move(9, 9, 1)
    board.play_move(16, 3, 2)
    

    engine.set_mcts_params(depth=15, width=30, exploration_rate=1.0)
    print(f"✓ 设置MCTS参数: depth=15, width=30")
    

    print(f"\n✓ 执行MCTS搜索 (2秒)...")
    best_move = engine.mcts_search(board, time_budget_ms=2000)
    
    if best_move:
        x, y = best_move
        print(f"  最佳落子: ({x}, {y})")
    else:
        print(f"  ✗ 搜索失败")


def demo_world_model():
    
    print("\n" + "="*70)
    print("5. 世界模型 - 对手预测与战略规划")
    print("="*70)
    
    engine = GoEngine.create_with_inference()
    
    board = GoBoard()
    board.play_move(9, 9, 1)
    board.play_move(16, 3, 2)
    

    predictions = engine.predict_opponent(board, opponent_color=1, top_k=3)
    print(f"✓ 预测黑棋行动 (Top-3):")
    for i, pred in enumerate(predictions, 1):
        x, y = pred['move']
        prob = pred['probability']
        threat = pred['threat_level']
        print(f"  {i}. ({x}, {y}) - 概率: {prob:.3f}, 威胁: {threat:.3f}")
    

    plan = engine.plan_strategy(board, horizon=10)
    print(f"\n✓ 长期战略规划 (10步):")
    print(f"  预期结果: {plan['expected_outcome']:.4f}")
    print(f"  关键状态数: {plan['key_states_count']}")
    

    moves = [(3, 3), (15, 15)]
    rollout = engine.imagine_future(board, moves)
    if rollout:
        print(f"\n✓ 推演未来:")
        print(f"  最终价值: {rollout['final_value']:.4f}")
        print(f"  累积奖励: {rollout['cumulative_reward']:.4f}")


def demo_full_inference():
    
    print("\n" + "="*70)
    print("6. 完整推理 - C++高性能推理流程")
    print("="*70)
    
    engine = GoEngine.create_with_inference()
    

    models = engine.list_models('nn')
    if not models:
        print("✗ 未找到可用的神经网络模型")
        return
    
    model_name = models[0]
    engine.load_neural_network(model_name)
    
    board = GoBoard()
    board.play_move(9, 9, 1)
    board.play_move(16, 3, 2)
    board.play_move(3, 15, 1)
    

    print(f"✓ 执行完整推理 (3秒)...")
    best_move = engine.full_inference(board, time_budget_ms=3000)
    
    if best_move:
        x, y = best_move
        print(f"  最佳落子: ({x}, {y})")
    else:
        print(f"  PASS")


def demo_resource_management():
    
    print("\n" + "="*70)
    print("7. 资源管理 - 算力分配查询")
    print("="*70)
    
    engine = GoEngine.create_with_inference()
    

    alloc = engine.get_resource_allocation()
    print(f"✓ 当前资源分配:")
    print(f"  MCTS引擎: {alloc['mcts']*100:.1f}%")
    print(f"  神经网络: {alloc['nn']*100:.1f}%")
    print(f"  辅助算法: {alloc['auxiliary']*100:.1f}%")
    

    models = engine.list_models('nn')
    print(f"\n✓ 可用的神经网络模型:")
    for model in models:
        print(f"  - {model}")


def demo_opening_model():
    
    print("\n" + "="*70)
    print("8. 开局参考模型 - 专业布局建议")
    print("="*70)
    
    engine = GoEngine.create_with_inference()
    

    success = engine.load_opening_model('opening_v1')
    print(f"{'✓' if success else '✗'} 加载开局参考模型: opening_v1")
    
    if not success:
        print("  提示: 开局模型文件尚未训练，此接口已准备好")
        return
    
    board = GoBoard()
    

    print(f"\n✓ 开局参考模型已加载")
    print(f"  可用于获取专业布局建议")


def demo_meta_learning():
    
    print("\n" + "="*70)
    print("9. 三元元强化学习 - 在线自适应优化")
    print("="*70)
    
    engine = GoEngine.create_with_inference()
    

    engine.switch_to_training_mode()
    print(f"✓ 切换到训练模式（启用元强化学习）")
    print(f"  - 硬件适配器：动态调度算力")
    print(f"  - 棋局决策器：在线优化落子策略")
    print(f"  - MCTS参数学习器：自主调整搜索参数")
    

    board = GoBoard()
    board.play_move(9, 9, 1)
    board.play_move(16, 3, 2)
    
    print(f"\n✓ 开始收集训练数据...")
    print(f"  当前局面哈希: {board.get_hash()}")
    

    engine.switch_to_inference_mode()
    print(f"\n✓ 切换到推理模式（禁用在线学习）")
    print(f"  系统使用已优化的参数进行纯推理")


def main():
    
    print("\n" + "="*70)
    print("          围棋AI Python接口完整演示")
    print("="*70)
    
    try:
        demo_basic_usage()
        demo_ags_evaluator()
        demo_neural_network()
        demo_mcts()
        demo_world_model()
        demo_full_inference()
        demo_resource_management()
        demo_opening_model()
        demo_meta_learning()
        
        print("\n" + "="*70)
        print("          ✓ 所有演示完成！")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
