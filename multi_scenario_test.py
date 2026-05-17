import numpy as np
import json
import os
from simulation_platform import SimulationPlatform

class MultiScenarioTester:
    def __init__(self):
        self.platform = SimulationPlatform()
        self.scenarios = ['low_density', 'medium_density', 'high_density']
        self.algorithms = ['ppo', 'greedy', 'static']
        self.results = {}
    
    def run_all_tests(self):
        """运行所有场景的测试"""
        for scenario in self.scenarios:
            print(f"\n=== 测试 {scenario} 场景 ===")
            self.results[scenario] = {}
            
            for algorithm in self.algorithms:
                print(f"运行 {algorithm} 算法...")
                result = self.platform.run_simulation(scenario, algorithm)
                self.results[scenario][algorithm] = result
        
        # 保存测试结果
        self._save_results()
        # 生成性能报告
        self._generate_report()
    
    def _save_results(self):
        """保存测试结果"""
        results_dir = os.path.join('simulation', 'results')
        os.makedirs(results_dir, exist_ok=True)
        
        with open(os.path.join(results_dir, 'test_results.json'), 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print("测试结果已保存到 simulation/results/test_results.json")
    
    def _generate_report(self):
        """生成性能报告"""
        results_dir = os.path.join('simulation', 'results')
        report_path = os.path.join(results_dir, 'performance_report.md')
        
        with open(report_path, 'w') as f:
            f.write('# 多场景算法性能对比报告\n\n')
            
            # 表头
            f.write('| 场景 | 算法 | 资源利用率 | 平均时延(ms) | 感知精度 | 吞吐量(Gbps) | 丢包率 |\n')
            f.write('|------|------|------------|-------------|----------|-------------|--------|\n')
            
            # 数据行
            for scenario in self.scenarios:
                for algorithm in self.algorithms:
                    result = self.results[scenario][algorithm]
                    f.write(f"| {scenario} | {algorithm} | {result['resource_utilization']:.2f} | {result['average_latency']:.2f} | {result['sensing_accuracy']:.2f} | {result['throughput']:.2f} | {result['packet_loss']:.2f} |\n")
                f.write('|------|------|------------|-------------|----------|-------------|--------|\n')
            
            # 性能分析
            f.write('\n## 性能分析\n\n')
            
            # 每个场景的最佳算法
            for scenario in self.scenarios:
                f.write(f"### {scenario} 场景\n")
                
                # 资源利用率最高
                best_util = max(self.algorithms, key=lambda algo: self.results[scenario][algo]['resource_utilization'])
                # 时延最低
                best_latency = max(self.algorithms, key=lambda algo: -self.results[scenario][algo]['average_latency'])
                # 感知精度最高
                best_accuracy = max(self.algorithms, key=lambda algo: self.results[scenario][algo]['sensing_accuracy'])
                
                f.write(f"- 资源利用率最高: {best_util} ({self.results[scenario][best_util]['resource_utilization']:.2f})\n")
                f.write(f"- 时延最低: {best_latency} ({self.results[scenario][best_latency]['average_latency']:.2f}ms)\n")
                f.write(f"- 感知精度最高: {best_accuracy} ({self.results[scenario][best_accuracy]['sensing_accuracy']:.2f})\n\n")
            
            # 算法总体表现
            f.write("### 算法总体表现\n")
            for algorithm in self.algorithms:
                avg_util = np.mean([self.results[scenario][algorithm]['resource_utilization'] for scenario in self.scenarios])
                avg_latency = np.mean([self.results[scenario][algorithm]['average_latency'] for scenario in self.scenarios])
                avg_accuracy = np.mean([self.results[scenario][algorithm]['sensing_accuracy'] for scenario in self.scenarios])
                
                f.write(f"- {algorithm}: 平均资源利用率 {avg_util:.2f}, 平均时延 {avg_latency:.2f}ms, 平均感知精度 {avg_accuracy:.2f}\n")
        
        print(f"性能报告已生成到 {report_path}")
    
    def visualize_comparison(self):
        """可视化算法比较结果"""
        for scenario in self.scenarios:
            print(f"生成 {scenario} 场景的算法比较可视化...")
            self.platform.compare_algorithms(scenario)

if __name__ == "__main__":
    tester = MultiScenarioTester()
    tester.run_all_tests()
    tester.visualize_comparison()
