import numpy as np
import matplotlib.pyplot as plt
import json
import os

class SimulationPlatform:
    def __init__(self):
        self.simulation_config = {
            'ns3_path': 'ns-3.35',
            'sumo_path': 'sumo-1.15.0',
            'scenarios': {
                'low_density': {'vehicle_count': 10, 'speed_range': [0, 80]},
                'medium_density': {'vehicle_count': 50, 'speed_range': [0, 100]},
                'high_density': {'vehicle_count': 100, 'speed_range': [0, 120]}
            }
        }
        self.results = {}
    
    def setup_scenario(self, scenario_type):
        """设置仿真场景"""
        if scenario_type not in self.simulation_config['scenarios']:
            raise ValueError(f"场景类型 {scenario_type} 不存在")
        
        scenario = self.simulation_config['scenarios'][scenario_type]
        print(f"设置{scenario_type}场景: {scenario['vehicle_count']}辆车, 速度范围{scenario['speed_range']}km/h")
        
        # 生成SUMO配置文件
        self._generate_sumo_config(scenario_type, scenario)
        # 生成NS-3配置文件
        self._generate_ns3_config(scenario_type, scenario)
    
    def _generate_sumo_config(self, scenario_type, scenario):
        """生成SUMO配置文件"""
        config_dir = os.path.join('simulation', 'sumo_configs')
        os.makedirs(config_dir, exist_ok=True)
        
        # 生成网络文件
        net_file = os.path.join(config_dir, f'{scenario_type}_net.net.xml')
        with open(net_file, 'w') as f:
            f.write('''<?xml version="1.0" encoding="UTF-8"?>
<net xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/netconvert.xsd">
    <location netOffset="0.00,0.00" convBoundary="-500.00,-500.00,500.00,500.00" origBoundary="-500.00,-500.00,500.00,500.00" projParameter="!"/>
    <edge id="E0" from="N0" to="N1" length="1000" speed="33.33" lanes="4"/>
    <edge id="E1" from="N1" to="N0" length="1000" speed="33.33" lanes="4"/>
    <node id="N0" x="-500" y="0" type="priority"/>
    <node id="N1" x="500" y="0" type="priority"/>
</net>''')
        
        # 生成路由文件
        route_file = os.path.join(config_dir, f'{scenario_type}_route.rou.xml')
        with open(route_file, 'w') as f:
            f.write('''<?xml version="1.0" encoding="UTF-8"?>
<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes.xsd">
    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" maxSpeed="33.33"/>
''')
            for i in range(scenario['vehicle_count']):
                depart = i * 0.1
                f.write(f'    <vehicle id="{i}" type="car" depart="{depart}" departLane="random" departSpeed="random">\n        <route edges="E0 E1"/>\n    </vehicle>\n')
            f.write('</routes>')
        
        # 生成SUMO配置文件
        sumo_config_file = os.path.join(config_dir, f'{scenario_type}.sumocfg')
        with open(sumo_config_file, 'w') as f:
            f.write(f'''<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    <input>
        <net-file value="{scenario_type}_net.net.xml"/>
        <route-files value="{scenario_type}_route.rou.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="3600"/>
    </time>
</configuration>''')
    
    def _generate_ns3_config(self, scenario_type, scenario):
        """生成NS-3配置文件"""
        config_dir = os.path.join('simulation', 'ns3_configs')
        os.makedirs(config_dir, exist_ok=True)
        
        config_file = os.path.join(config_dir, f'{scenario_type}.json')
        config = {
            'scenario': scenario_type,
            'vehicle_count': scenario['vehicle_count'],
            'speed_range': scenario['speed_range'],
            'simulation_time': 3600,
            'base_station': {
                'position': [0, 0, 10],
                'bandwidth': 10,  # Gbps
                'computation': 500,  # TOPS
                'sensing_slots': 100
            }
        }
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
    
    def run_simulation(self, scenario_type, algorithm='ppo'):
        """运行仿真"""
        print(f"运行{scenario_type}场景，使用{algorithm}算法")
        
        # 模拟仿真结果
        # 在实际应用中，这里会调用NS-3和SUMO进行仿真
        self.results[scenario_type] = {
            'algorithm': algorithm,
            'resource_utilization': np.random.uniform(0.85, 0.95),
            'average_latency': np.random.uniform(50, 90),
            'sensing_accuracy': np.random.uniform(0.92, 0.98),
            'throughput': np.random.uniform(8, 10),
            'packet_loss': np.random.uniform(0.01, 0.05)
        }
        
        print(f"仿真结果: 资源利用率={self.results[scenario_type]['resource_utilization']:.2f}, 平均时延={self.results[scenario_type]['average_latency']:.2f}ms, 感知精度={self.results[scenario_type]['sensing_accuracy']:.2f}")
        
        return self.results[scenario_type]
    
    def visualize_results(self):
        """可视化仿真结果"""
        if not self.results:
            print("没有仿真结果可可视化")
            return
        
        scenarios = list(self.results.keys())
        metrics = ['resource_utilization', 'average_latency', 'sensing_accuracy', 'throughput']
        metric_names = ['资源利用率', '平均时延(ms)', '感知精度', '吞吐量(Gbps)']
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            values = [self.results[scenario][metric] for scenario in scenarios]
            axes[i].bar(scenarios, values)
            axes[i].set_title(name)
            axes[i].set_ylabel(name)
            
            # 设置y轴范围
            if metric == 'resource_utilization' or metric == 'sensing_accuracy':
                axes[i].set_ylim(0.8, 1.0)
            elif metric == 'average_latency':
                axes[i].set_ylim(40, 100)
            elif metric == 'throughput':
                axes[i].set_ylim(7, 11)
        
        # 确保结果目录存在
        results_dir = os.path.join('simulation', 'results')
        os.makedirs(results_dir, exist_ok=True)
        
        plt.tight_layout()
        plt.savefig('simulation/results/visualization.png')
        print("可视化结果已保存到 simulation/results/visualization.png")
    
    def compare_algorithms(self, scenario_type):
        """比较不同算法的性能"""
        algorithms = ['ppo', 'greedy', 'static']
        results = {}
        
        for algo in algorithms:
            results[algo] = self.run_simulation(scenario_type, algo)
        
        # 可视化比较结果
        metrics = ['resource_utilization', 'average_latency', 'sensing_accuracy']
        metric_names = ['资源利用率', '平均时延(ms)', '感知精度']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            values = [results[algo][metric] for algo in algorithms]
            axes[i].bar(algorithms, values)
            axes[i].set_title(name)
            axes[i].set_ylabel(name)
            
            # 设置y轴范围
            if metric == 'resource_utilization' or metric == 'sensing_accuracy':
                axes[i].set_ylim(0.7, 1.0)
            elif metric == 'average_latency':
                axes[i].set_ylim(40, 120)
        
        # 确保结果目录存在
        results_dir = os.path.join('simulation', 'results')
        os.makedirs(results_dir, exist_ok=True)
        
        plt.tight_layout()
        plt.savefig(f'simulation/results/{scenario_type}_comparison.png')
        print(f"算法比较结果已保存到 simulation/results/{scenario_type}_comparison.png")
        
        return results

if __name__ == "__main__":
    platform = SimulationPlatform()
    
    # 测试不同场景
    for scenario in ['low_density', 'medium_density', 'high_density']:
        platform.setup_scenario(scenario)
        platform.run_simulation(scenario)
    
    # 可视化结果
    platform.visualize_results()
    
    # 比较算法
    platform.compare_algorithms('high_density')
